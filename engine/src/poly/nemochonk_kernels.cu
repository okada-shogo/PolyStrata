// src/poly/nemochonk_kernels.cu - NemoChonk's kernels: static hyper-connections, relu^2 clamped rows, the gated
// delta-product (GDP) recurrence, causal DSA attention and the lightning indexer selection.
#include "strata/poly/nemochonk_kernels.hpp"

#include "strata/poly/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {

cudaStream_t cs(void* s) { return (cudaStream_t) s; }
int grid(int n, int b) { return (n + b - 1) / b; }
void ck(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
}

__device__ __forceinline__ float block_sum(float x, float* part) {
    x = warp_sum(x);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = x;
    __syncthreads();
    float s = 0.0f;
    for (int k = 0; k < int(blockDim.x) / 32; ++k) s += part[k];
    __syncthreads();
    return s;
}

__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }

__device__ __forceinline__ float conv_step(float x, float* st, const float* w) {
    const float y = st[0] * w[0] + st[1] * w[1] + st[2] * w[2] + x * w[3];
    st[0] = st[1];
    st[1] = st[2];
    st[2] = x;
    return silu(y);
}

// ---------------------------------------------------------------- relu^2 clamped

__global__ void relu2_clamp_rows_kernel(const float* __restrict__ x, float* __restrict__ out, int n, int rows,
                                        float clamp) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t all = (size_t) n * rows;
    if (i >= all) return;
    float v = x[i];
    if (clamp > 0.f) v = clamp * tanhf(v / clamp);
    if (v < 0.f) v = 0.f;
    out[i] = v * v;
}

// ---------------------------------------------------------------- static hyper-connections

__global__ void hc_static_read_kernel(const float* __restrict__ r, const float* __restrict__ w,
                                      float* __restrict__ out, int n_embd, int rows, int hc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    if (i >= n_embd || row >= rows) return;
    const float* rp = r + ((size_t) row * hc) * n_embd + i;
    float s = 0.f;
    for (int h = 0; h < hc; ++h) s += w[h] * rp[(size_t) h * n_embd];
    out[(size_t) row * n_embd + i] = s;
}

__global__ void hc_static_write_kernel(const float* __restrict__ update, const float* __restrict__ write_w,
                                       const float* __restrict__ mix, float* __restrict__ r, int n_embd, int rows,
                                       int hc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    if (i >= n_embd || row >= rows) return;
    float* rp = r + ((size_t) row * hc) * n_embd + i;
    float in[8];
    for (int s = 0; s < hc; ++s) in[s] = rp[(size_t) s * n_embd];
    const float u = update[(size_t) row * n_embd + i];
    float out[8];
    for (int dst = 0; dst < hc; ++dst) {
        float v = write_w[dst] * u;
        for (int src = 0; src < hc; ++src) v += mix[src + hc * dst] * in[src];
        out[dst] = v;
    }
    for (int s = 0; s < hc; ++s) rp[(size_t) s * n_embd] = out[s];
}

// ---------------------------------------------------------------- GDP recurrence

// One block a head; blockDim.x == 128 (one thread per key dimension), threads 0..63 also own the 64 value columns.
__global__ void gdp_layer_kernel(const float* __restrict__ q_proj, const float* __restrict__ k_proj,
                                 const float* __restrict__ v_proj, const float* __restrict__ alpha,
                                 const float* __restrict__ beta, const float* __restrict__ conv_w,
                                 const float* __restrict__ a_w, const float* __restrict__ dt_b,
                                 const float* __restrict__ gate_proj, const float* __restrict__ ssm_norm,
                                 float* __restrict__ conv_state, float* __restrict__ rec_state,
                                 float* __restrict__ out, int rows, int heads, int updates, float rms_eps,
                                 bool has_decay_min, float decay_min) {
    constexpr int D = 128, V = 64;
    __shared__ float s_state[V * D];
    __shared__ float s_q[D], s_k[D], s_v[V], s_rawout[V], red[4];
    const int tid = threadIdx.x;
    const int head = blockIdx.x;
    if (head >= heads) return;
    const int q_width = heads * D;
    const int k_width = updates * q_width;
    const int v_width = updates * heads * V;
    const int gate_width = heads * V;
    const int beta_width = updates * heads;

    for (int idx = tid; idx < V * D; idx += blockDim.x)
        s_state[idx] = rec_state[(size_t) head * V * D + idx];

    const int cq = head * D + tid;
    const int ck0 = q_width + head * D + tid;
    float qs[3] = {0, 0, 0}, qw[4] = {0, 0, 0, 0};
    float ks[3][3] = {}, kw[3][4] = {};
    float vs[3][3] = {}, vw[3][4] = {};
    {
        const int c = cq;
        for (int j = 0; j < 3; ++j) qs[j] = conv_state[(size_t) c * 3 + j];
        for (int j = 0; j < 4; ++j) qw[j] = conv_w[(size_t) c * 4 + j];
    }
    for (int u = 0; u < updates; ++u) {
        const int c = ck0 + u * q_width;
        for (int j = 0; j < 3; ++j) ks[u][j] = conv_state[(size_t) c * 3 + j];
        for (int j = 0; j < 4; ++j) kw[u][j] = conv_w[(size_t) c * 4 + j];
    }
    if (tid < V) {
        for (int u = 0; u < updates; ++u) {
            const int c = q_width + updates * q_width + u * heads * V + head * V + tid;
            for (int j = 0; j < 3; ++j) vs[u][j] = conv_state[(size_t) c * 3 + j];
            for (int j = 0; j < 4; ++j) vw[u][j] = conv_w[(size_t) c * 4 + j];
        }
    }

    const float scale = 1.0f / sqrtf((float) D);
    for (int row = 0; row < rows; ++row) {
        // q conv and L2 norm
        const float xq = q_proj[(size_t) row * q_width + cq];
        const float qval = conv_step(xq, qs, qw);
        float qss = block_sum(qval * qval, red);
        s_q[tid] = qval * rsqrtf(qss + 1e-6f);

        // decay for this token's first update
        float al = alpha[(size_t) row * heads + head] + dt_b[head];
        float sp = al > 20.0f ? al : log1pf(expf(al));
        float g = sp * a_w[head];
        if (has_decay_min) g = fminf(fmaxf(g, decay_min), 0.0f);
        const float decay0 = expf(g);

        for (int u = 0; u < updates; ++u) {
            const float xk = k_proj[(size_t) row * k_width + u * q_width + cq];
            const float kraw = conv_step(xk, ks[u], kw[u]);
            float kss = block_sum(kraw * kraw, red);
            s_k[tid] = kraw * rsqrtf(kss + 1e-6f);
            if (tid < V) {
                const float xv = v_proj[(size_t) row * v_width + u * heads * V + head * V + tid];
                s_v[tid] = conv_step(xv, vs[u], vw[u]);
            }
            __syncthreads();
            const float beta_val = 1.0f / (1.0f + expf(-beta[(size_t) row * beta_width + u * heads + head]));
            const float decay = u == 0 ? decay0 : 1.0f;
            if (tid < V) {
                const int col = tid;
                float* sp_col = s_state + col * D;
                float kv = 0.f;
                for (int i = 0; i < D; ++i) kv += sp_col[i] * s_k[i];
                const float delta = (s_v[col] - decay * kv) * beta_val;
                for (int i = 0; i < D; ++i) sp_col[i] = decay * sp_col[i] + s_k[i] * delta;
                if (u == updates - 1) {
                    float dotq = 0.f;
                    for (int i = 0; i < D; ++i) dotq += sp_col[i] * s_q[i];
                    const float raw = dotq * scale;
                    const float gv = gate_proj[(size_t) row * gate_width + head * V + col];
                    s_rawout[col] = raw * silu(gv);
                }
            }
            __syncthreads();
            if (u == updates - 1) {
                const float vv = tid < V ? s_rawout[tid] : 0.f;
                const float ss = block_sum(vv * vv, red);
                if (tid < V) {
                    const int col = tid;
                    out[(size_t) row * gate_width + head * V + col] =
                        s_rawout[col] * rsqrtf(ss / (float) V + rms_eps) * ssm_norm[head * V + col];
                }
            }
        }
        __syncthreads();
    }

    // write back recurrent state and conv state
    for (int idx = tid; idx < V * D; idx += blockDim.x)
        rec_state[(size_t) head * V * D + idx] = s_state[idx];
    {
        const int c = cq;
        for (int j = 0; j < 3; ++j) conv_state[(size_t) c * 3 + j] = qs[j];
    }
    for (int u = 0; u < updates; ++u) {
        const int c = ck0 + u * q_width;
        for (int j = 0; j < 3; ++j) conv_state[(size_t) c * 3 + j] = ks[u][j];
    }
    if (tid < V) {
        for (int u = 0; u < updates; ++u) {
            const int c = q_width + updates * q_width + u * heads * V + head * V + tid;
            for (int j = 0; j < 3; ++j) conv_state[(size_t) c * 3 + j] = vs[u][j];
        }
    }
}

// ---------------------------------------------------------------- DSA attention

__global__ void nemochonk_attend_kernel(const float* __restrict__ q, const uint16_t* __restrict__ kc,
                                        const uint16_t* __restrict__ vc, const int32_t* __restrict__ sel,
                                        const int32_t* __restrict__ sel_n, int sel_stride, int64_t pos, int rows,
                                        float* __restrict__ out, int dim, int n_head, float scale) {
    const int t = blockIdx.x;
    if (t >= rows) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int h0 = warp * 2, h1 = warp * 2 + 1;
    if (h1 >= n_head) return;
    const int nvals = dim / 32;   // <= 8 (engine checks dim <= 256)
    const int d0 = lane * nvals;
    const int64_t p = pos + t;
    const int causal = (int) (p + 1);
    const int ns = sel ? sel_n[t] : 0;
    const int nkeys = ns > 0 ? ns : causal;

    float q0[8], q1[8];
    for (int k = 0; k < nvals; ++k) {
        q0[k] = q[((size_t) t * n_head + h0) * dim + d0 + k];
        q1[k] = q[((size_t) t * n_head + h1) * dim + d0 + k];
    }
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
    float acc0[8] = {}, acc1[8] = {};
    for (int ii = 0; ii < nkeys; ++ii) {
        const int j = ns > 0 ? sel[(size_t) t * sel_stride + ii] : ii;
        const uint16_t* krow = kc + (size_t) j * dim + d0;
        const uint16_t* vrow = vc + (size_t) j * dim + d0;
        float kk[8], vv[8];
        for (int k = 0; k < nvals; ++k) {
            kk[k] = __half2float(*reinterpret_cast<const __half*>(&krow[k]));
            vv[k] = __half2float(*reinterpret_cast<const __half*>(&vrow[k]));
        }
        float dot0 = 0.f, dot1 = 0.f;
        for (int k = 0; k < nvals; ++k) {
            dot0 += q0[k] * kk[k];
            dot1 += q1[k] * kk[k];
        }
        {
            float d = dot0;
            for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
            const float sc = d * scale;
            const float nm = fmaxf(m0, sc);
            const float alpha = expf(m0 - nm);
            const float pv = expf(sc - nm);
            l0 = l0 * alpha + pv;
            for (int k = 0; k < nvals; ++k) acc0[k] = acc0[k] * alpha + pv * vv[k];
            m0 = nm;
        }
        {
            float d = dot1;
            for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
            const float sc = d * scale;
            const float nm = fmaxf(m1, sc);
            const float alpha = expf(m1 - nm);
            const float pv = expf(sc - nm);
            l1 = l1 * alpha + pv;
            for (int k = 0; k < nvals; ++k) acc1[k] = acc1[k] * alpha + pv * vv[k];
            m1 = nm;
        }
    }
    const float inv0 = l0 > 0.f ? 1.0f / l0 : 0.f, inv1 = l1 > 0.f ? 1.0f / l1 : 0.f;
    for (int k = 0; k < nvals; ++k) {
        out[((size_t) t * n_head + h0) * dim + d0 + k] = acc0[k] * inv0;
        out[((size_t) t * n_head + h1) * dim + d0 + k] = acc1[k] * inv1;
    }
}

// ---------------------------------------------------------------- indexer top-k selection

__device__ __forceinline__ uint32_t ordered_key(float f) {
    const uint32_t b = __float_as_uint(f);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// One block (256 threads) a query row.  score_buf holds at least pos_row+1 floats.
__global__ void idx_select_row_kernel(const float* __restrict__ q_row, const float* __restrict__ w_row,
                                      const uint16_t* __restrict__ kc, float* __restrict__ score_buf,
                                      int32_t* __restrict__ sel_row, int32_t* __restrict__ n_out, int p, int top_k,
                                      int dim, int heads, float wscale) {
    __shared__ float sq[4 * 128];
    __shared__ float sw[4];
    __shared__ uint32_t hist[256];
    __shared__ int chosen;
    __shared__ int cnt;
    const int tid = threadIdx.x;
    const int qn = dim * heads;
    for (int i = tid; i < qn; i += blockDim.x) sq[i] = q_row[i];
    for (int i = tid; i < heads; i += blockDim.x) sw[i] = w_row[i] * wscale;
    __syncthreads();
    for (int j = tid; j <= p; j += blockDim.x) {
        const uint16_t* k = kc + (size_t) j * dim;
        float score = 0.f;
        for (int h = 0; h < heads; ++h) {
            const float* qh = sq + h * dim;
            float dot = 0.f;
            for (int d = 0; d < dim; ++d) dot += qh[d] * __half2float(*reinterpret_cast<const __half*>(&k[d]));
            score += fmaxf(dot, 0.f) * sw[h];
        }
        score_buf[j] = score;
    }
    __syncthreads();
    uint32_t prefix = 0, mask = 0;
    int remaining = top_k;
    if (top_k > p + 1) top_k = p + 1;
    remaining = top_k;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        for (int j = tid; j <= p; j += blockDim.x) {
            const uint32_t key = ordered_key(score_buf[j]);
            if ((key & mask) == prefix) atomicAdd(&hist[(key >> shift) & 0xffu], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            int chosen_bin = 0;
            for (int b = 255; b >= 0; --b) {
                const int c = (int) hist[b];
                if (c >= remaining) {
                    chosen_bin = b;
                    break;
                }
                remaining -= c;
            }
            chosen = chosen_bin;
        }
        __syncthreads();
        prefix |= (uint32_t) chosen << shift;
        mask |= 0xffu << shift;
    }
    const uint32_t threshold = prefix;
    if (tid == 0) cnt = 0;
    __syncthreads();
    for (int j = tid; j <= p; j += blockDim.x) {
        const uint32_t key = ordered_key(score_buf[j]);
        if (key > threshold) {
            const int at = atomicAdd(&cnt, 1);
            if (at < top_k) sel_row[at] = j;
        }
    }
    __syncthreads();
    if (tid == 0) {
        int n = cnt;
        int need = top_k - n;
        for (int j = 0; j <= p && need > 0; ++j) {
            const uint32_t key = ordered_key(score_buf[j]);
            if (key == threshold) {
                sel_row[n++] = j;
                --need;
            }
        }
        *n_out = n;
    }
}

}  // namespace

void relu2_clamp_rows(const float* x, float* out, int n, int rows, float clamp, void* stream) {
    const size_t all = (size_t) n * (size_t) rows;
    if (all == 0) return;
    relu2_clamp_rows_kernel<<<grid((int) all, 256), 256, 0, cs(stream)>>>(x, out, n, rows, clamp);
    ck("relu2_clamp_rows");
}

void hc_static_read(const float* r, const float* w, float* tmp, const float* norm, float* out, int n_embd, int rows,
                    int hc, float eps, void* stream) {
    if (rows <= 0) return;
    hc_static_read_kernel<<<dim3(grid(n_embd, 256), rows), 256, 0, cs(stream)>>>(r, w, tmp, n_embd, rows, hc);
    ck("hc_static_read");
    rms_norm(tmp, norm, out, n_embd, rows, eps, stream);
}

void hc_static_write(const float* update, const float* write_w, const float* mix, float* r, int n_embd, int rows,
                     int hc, void* stream) {
    if (rows <= 0) return;
    hc_static_write_kernel<<<dim3(grid(n_embd, 256), rows), 256, 0, cs(stream)>>>(update, write_w, mix, r, n_embd,
                                                                                  rows, hc);
    ck("hc_static_write");
}

void gdp_layer(const float* q_proj, const float* k_proj, const float* v_proj, const float* alpha,
               const float* beta, const float* conv_w, const float* a, const float* dt_b, const float* gate_proj,
               const float* ssm_norm, float* conv_state, float* rec_state, float* out, int rows, int heads,
               int updates, float rms_eps, bool has_decay_min, float decay_min, void* stream) {
    if (rows <= 0) return;
    gdp_layer_kernel<<<heads, 128, 0, cs(stream)>>>(q_proj, k_proj, v_proj, alpha, beta, conv_w, a, dt_b, gate_proj,
                                                    ssm_norm, conv_state, rec_state, out, rows, heads, updates, rms_eps,
                                                    has_decay_min, decay_min);
    ck("gdp_layer");
}

void nemochonk_attend(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, const int32_t* sel,
                      const int32_t* sel_n, int sel_stride, int64_t pos, int rows, float* out, int dim, int n_head,
                      float scale, void* stream) {
    if (rows <= 0) return;
    if (dim % 32 != 0 || dim > 256 || n_head % 2 != 0)
        throw std::invalid_argument("nemochonk_attend: dim must be a multiple of 32 up to 256 and heads even");
    nemochonk_attend_kernel<<<rows, 256, 0, cs(stream)>>>(q, k_cache, v_cache, sel, sel_n, sel_stride, pos, rows, out,
                                                           dim, n_head, scale);
    ck("nemochonk_attend");
}

void nemochonk_idx_select_row(const float* q_row, const float* w_row, const uint16_t* k_cache, float* score_buf,
                              int32_t* sel_row, int32_t* n_out, int64_t pos_row, int top_k, int dim, int heads,
                              float wscale, void* stream) {
    if (pos_row < 0) throw std::invalid_argument("nemochonk_idx_select_row: negative position");
    if (dim != 128 || heads > 4) throw std::invalid_argument("nemochonk_idx_select_row: dim 128 and <= 4 heads");
    idx_select_row_kernel<<<1, 256, 0, cs(stream)>>>(q_row, w_row, k_cache, score_buf, sel_row, n_out, (int) pos_row,
                                                     top_k, dim, heads, wscale);
    ck("nemochonk_idx_select_row");
}

}  // namespace strata::poly

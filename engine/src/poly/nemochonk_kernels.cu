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

__device__ __forceinline__ float group4_sum(float x) {
    x += __shfl_xor_sync(0xffffffffu, x, 1);
    x += __shfl_xor_sync(0xffffffffu, x, 2);
    return x;
}

// One block a head, 256 threads.  Each thread owns 32 of the 128 key dimensions of one value column
// (64 columns x 4 parts): the recurrent state lives in registers and the 4 partial dot products of a
// column are reduced with two shuffle-xor steps inside a warp.  The activation vector's conv+norm runs
// on 128 threads; its 128 values and the 3 x 64 value-conv outputs are communicated through shared memory.
__global__ void gdp_layer_kernel(const float* __restrict__ q_proj, const float* __restrict__ k_proj,
                                 const float* __restrict__ v_proj, const float* __restrict__ alpha,
                                 const float* __restrict__ beta, const float* __restrict__ conv_w,
                                 const float* __restrict__ a_w, const float* __restrict__ dt_b,
                                 const float* __restrict__ gate_proj, const float* __restrict__ ssm_norm,
                                 float* __restrict__ conv_state, float* __restrict__ rec_state,
                                 float* __restrict__ out, int rows, int heads, int updates, float rms_eps,
                                 bool has_decay_min, float decay_min) {
    constexpr int D = 128, V = 64, UPD = 3;
    __shared__ float s_q[D];    // index j*4 + part (j = 0..31, part = 0..3)
    __shared__ float s_k[D];
    __shared__ float s_v[UPD * V];
    __shared__ float s_rawout[V];
    __shared__ float red[8];
    __shared__ float s_beta[UPD];
    __shared__ float s_decay;
    const int tid = threadIdx.x;
    const int head = blockIdx.x;
    if (head >= heads) return;
    const int warp = tid >> 5, lane = tid & 31;
    const int col = warp * 8 + (lane >> 2);
    const int part = lane & 3;
    const int q_width = heads * D;
    const int k_width = UPD * q_width;
    const int v_width = UPD * heads * V;
    const int gate_width = heads * V;
    const int beta_width = UPD * heads;
    const float scale = 1.0f / sqrtf((float) D);

    // ---- persistent state in registers ----
    float st[32];
#pragma unroll
    for (int j = 0; j < 32; ++j)
        st[j] = rec_state[(size_t) head * V * D + (size_t) col * D + part * 32 + j];

    // q/k conv state (threads 0..127 own one key dimension) and v conv state (threads 0..191 own one
    // update x column channel); updated across all rows of the call and written back at the end.
    float qs[3], qw[4];
    float ks[UPD][3], kw[UPD][4];
    const int vd = tid;   // valid < 128
    if (tid < D) {
        const int cq = head * D + vd;
#pragma unroll
        for (int j = 0; j < 3; ++j) qs[j] = conv_state[(size_t) cq * 3 + j];
#pragma unroll
        for (int j = 0; j < 4; ++j) qw[j] = conv_w[(size_t) cq * 4 + j];
        const int ck0 = q_width + head * D + vd;
#pragma unroll
        for (int u = 0; u < UPD; ++u) {
            const int c = ck0 + u * q_width;
#pragma unroll
            for (int j = 0; j < 3; ++j) ks[u][j] = conv_state[(size_t) c * 3 + j];
#pragma unroll
            for (int j = 0; j < 4; ++j) kw[u][j] = conv_w[(size_t) c * 4 + j];
        }
    }
    float vs[3], vw[4];
    const int vch = tid;   // valid < UPD*V = 192
    if (tid < UPD * V) {
        const int u = tid / V, vc = tid - u * V;
        const int c = q_width + UPD * q_width + u * heads * V + head * V + vc;
#pragma unroll
        for (int j = 0; j < 3; ++j) vs[j] = conv_state[(size_t) c * 3 + j];
#pragma unroll
        for (int j = 0; j < 4; ++j) vw[j] = conv_w[(size_t) c * 4 + j];
    }
    const float a_w_head = a_w[head], dt_b_head = dt_b[head];

    for (int row = 0; row < rows; ++row) {
        if (tid < UPD) {
            const float b = beta[(size_t) row * beta_width + tid * heads + head];
            s_beta[tid] = 1.0f / (1.0f + expf(-b));
        }
        if (tid == 0) {
            const float al = alpha[(size_t) row * heads + head] + dt_b_head;
            const float sp = al > 20.0f ? al : log1pf(expf(al));
            float g = sp * a_w_head;
            if (has_decay_min) g = fminf(fmaxf(g, decay_min), 0.0f);
            s_decay = expf(g);
        }
        if (tid < UPD * V) {
            const int u = tid / V, vc = tid - u * V;
            const float xv = v_proj[(size_t) row * v_width + u * heads * V + head * V + vc];
            s_v[tid] = conv_step(xv, vs, vw);
        }
        // q conv + L2 norm (all threads take part in block_sum; only 0..127 compute a value)
        float qval = 0.f;
        if (tid < D) qval = conv_step(q_proj[(size_t) row * q_width + head * D + vd], qs, qw);
        const float qss = block_sum(qval * qval, red);
        if (tid < D) {
            const int p = tid >> 5, j = tid & 31;
            s_q[j * 4 + p] = qval * rsqrtf(qss + 1e-6f);
        }

#pragma unroll
        for (int u = 0; u < UPD; ++u) {
            float kraw = 0.f;
            if (tid < D) kraw = conv_step(k_proj[(size_t) row * k_width + u * q_width + head * D + vd], ks[u], kw[u]);
            const float kss = block_sum(kraw * kraw, red);
            if (tid < D) {
                const int p = tid >> 5, j = tid & 31;
                s_k[j * 4 + p] = kraw * rsqrtf(kss + 1e-6f);
            }
            __syncthreads();
            const float decay = u == 0 ? s_decay : 1.0f;
            const float bv = s_beta[u];
            const float sv = s_v[u * V + col];
            float kv0 = 0.f, kv1 = 0.f, kv2 = 0.f, kv3 = 0.f;
#pragma unroll
            for (int j = 0; j < 32; j += 4) {
                const float k0 = s_k[(j + 0) * 4 + part], k1 = s_k[(j + 1) * 4 + part];
                const float k2 = s_k[(j + 2) * 4 + part], k3 = s_k[(j + 3) * 4 + part];
                kv0 += st[j + 0] * k0;
                kv1 += st[j + 1] * k1;
                kv2 += st[j + 2] * k2;
                kv3 += st[j + 3] * k3;
            }
            const float kv = group4_sum((kv0 + kv1) + (kv2 + kv3));
            const float delta = (sv - decay * kv) * bv;
#pragma unroll
            for (int j = 0; j < 32; ++j) st[j] = decay * st[j] + s_k[j * 4 + part] * delta;
            if (u == UPD - 1) {
                float dq0 = 0.f, dq1 = 0.f, dq2 = 0.f, dq3 = 0.f;
#pragma unroll
                for (int j = 0; j < 32; j += 4) {
                    dq0 += st[j + 0] * s_q[(j + 0) * 4 + part];
                    dq1 += st[j + 1] * s_q[(j + 1) * 4 + part];
                    dq2 += st[j + 2] * s_q[(j + 2) * 4 + part];
                    dq3 += st[j + 3] * s_q[(j + 3) * 4 + part];
                }
                const float dotq = group4_sum((dq0 + dq1) + (dq2 + dq3));
                if (part == 0) {
                    const float raw = dotq * scale;
                    const float gv = gate_proj[(size_t) row * gate_width + head * V + col];
                    s_rawout[col] = raw * silu(gv);
                }
            }
        }
        __syncthreads();
        const float rv = tid < V ? s_rawout[tid] : 0.f;
        const float ss = block_sum(rv * rv, red);
        if (tid < V) {
            out[(size_t) row * gate_width + head * V + tid] =
                s_rawout[tid] * rsqrtf(ss / (float) V + rms_eps) * ssm_norm[head * V + tid];
        }
    }

#pragma unroll
    for (int j = 0; j < 32; ++j)
        rec_state[(size_t) head * V * D + (size_t) col * D + part * 32 + j] = st[j];
    if (tid < D) {
        const int cq = head * D + vd;
#pragma unroll
        for (int j = 0; j < 3; ++j) conv_state[(size_t) cq * 3 + j] = qs[j];
        const int ck0 = q_width + head * D + vd;
#pragma unroll
        for (int u = 0; u < UPD; ++u) {
            const int c = ck0 + u * q_width;
#pragma unroll
            for (int j = 0; j < 3; ++j) conv_state[(size_t) c * 3 + j] = ks[u][j];
        }
    }
    if (tid < UPD * V) {
        const int u = tid / V, vc = tid - u * V;
        const int c = q_width + UPD * q_width + u * heads * V + head * V + vc;
#pragma unroll
        for (int j = 0; j < 3; ++j) conv_state[(size_t) c * 3 + j] = vs[j];
    }
}

// ---------------------------------------------------------------- DSA attention

constexpr int kAttnTile = 16;

template <int NV>
__global__ void nemochonk_attend_kernel(const float* __restrict__ q, const uint16_t* __restrict__ kc,
                                        const uint16_t* __restrict__ vc, const int32_t* __restrict__ sel,
                                        const int32_t* __restrict__ sel_n, int sel_stride, int64_t pos, int rows,
                                        float* __restrict__ out, int dim, int n_head, float scale) {
    const int t = blockIdx.x;
    if (t >= rows) return;
    // K/V tile staged once in shared memory for all heads (MQA).  Layout [2][tile][256] floats:
    // 32 KiB, and lane-strided reads d = k*32 + lane are bank-conflict free.
    __shared__ float s_kv[2][kAttnTile][256];
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int h0 = warp * 2, h1 = warp * 2 + 1;
    const bool a0 = h0 < n_head, a1 = h1 < n_head;
    const int64_t p = pos + t;
    const int causal = (int) (p + 1);
    const int ns = sel ? sel_n[t] : 0;
    const bool use_sel = sel && ns > 0;
    const int nkeys = use_sel ? ns : causal;

    float q0[NV], q1[NV];
    if (a0) {
#pragma unroll
        for (int k = 0; k < NV; ++k) q0[k] = q[((size_t) t * n_head + h0) * dim + k * 32 + lane];
    }
    if (a1) {
#pragma unroll
        for (int k = 0; k < NV; ++k) q1[k] = q[((size_t) t * n_head + h1) * dim + k * 32 + lane];
    }
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
    float acc0[NV] = {}, acc1[NV] = {};

    for (int tile0 = 0; tile0 < nkeys; tile0 += kAttnTile) {
        const int tkeys = nkeys - tile0 < kAttnTile ? nkeys - tile0 : kAttnTile;
        // One key row at a time: 256 threads load K+V halves coalesced (each thread one half2 per key).
        for (int kk = 0; kk < tkeys; ++kk) {
            const int pos_k = tile0 + kk;
            const int key = use_sel ? sel[(size_t) t * sel_stride + pos_k] : pos_k;
            const int kv = tid >= 128;
            const int d2 = (tid & 127) * 2;
            const uint16_t* src = (kv ? vc : kc) + (size_t) key * dim + d2;
            const __half2 h = *reinterpret_cast<const __half2*>(src);
            const float2 f = __half22float2(h);
            float* dst = &s_kv[kv][kk][d2];
            dst[0] = f.x;
            dst[1] = f.y;
        }
        __syncthreads();
        for (int kk = 0; kk < tkeys; ++kk) {
            float kvv[NV], vvv[NV];
#pragma unroll
            for (int k = 0; k < NV; ++k) {
                kvv[k] = s_kv[0][kk][k * 32 + lane];
                vvv[k] = s_kv[1][kk][k * 32 + lane];
            }
            if (a0) {
                float d = 0.f;
#pragma unroll
                for (int k = 0; k < NV; ++k) d += q0[k] * kvv[k];
                for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
                const float sc = d * scale;
                const float nm = fmaxf(m0, sc);
                const float alpha = expf(m0 - nm);
                const float pv = expf(sc - nm);
                l0 = l0 * alpha + pv;
#pragma unroll
                for (int k = 0; k < NV; ++k) acc0[k] = acc0[k] * alpha + pv * vvv[k];
                m0 = nm;
            }
            if (a1) {
                float d = 0.f;
#pragma unroll
                for (int k = 0; k < NV; ++k) d += q1[k] * kvv[k];
                for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
                const float sc = d * scale;
                const float nm = fmaxf(m1, sc);
                const float alpha = expf(m1 - nm);
                const float pv = expf(sc - nm);
                l1 = l1 * alpha + pv;
#pragma unroll
                for (int k = 0; k < NV; ++k) acc1[k] = acc1[k] * alpha + pv * vvv[k];
                m1 = nm;
            }
        }
        __syncthreads();
    }
    if (a0) {
        const float inv0 = l0 > 0.f ? 1.0f / l0 : 0.f;
#pragma unroll
        for (int k = 0; k < NV; ++k) out[((size_t) t * n_head + h0) * dim + k * 32 + lane] = acc0[k] * inv0;
    }
    if (a1) {
        const float inv1 = l1 > 0.f ? 1.0f / l1 : 0.f;
#pragma unroll
        for (int k = 0; k < NV; ++k) out[((size_t) t * n_head + h1) * dim + k * 32 + lane] = acc1[k] * inv1;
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

__device__ int block_scan_inclusive(int v, int tid, int* warp_sums) {
    const int lane = tid & 31, wid = tid >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) warp_sums[wid] = x;
    __syncthreads();
    int total = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) total += warp_sums[w];
    int off = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) if (w < wid) off += warp_sums[w];
    __syncthreads();
    return (x + off) | (total << 16);
}

__global__ void idx_select_rows_kernel(const float* __restrict__ q_rows, const float* __restrict__ w_rows,
                                       const uint16_t* __restrict__ kc, float* __restrict__ scores,
                                       int32_t* __restrict__ sel_rows, int32_t* __restrict__ sel_n, int rows,
                                       int64_t base_pos, int top_k, int dim, int heads, float wscale, int sel_stride,
                                       int score_stride) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    __shared__ uint32_t hist[256];
    __shared__ int warp_sums[8];
    __shared__ int s_bin, s_sel_count;
    const int64_t p = base_pos + r;
    const int nkeys = (int) (p + 1);
    const int top = top_k < nkeys ? top_k : nkeys;
    float* const sc = scores + (size_t) r * score_stride;
    int32_t* const sel_row = sel_rows + (size_t) r * sel_stride;

    const float* const qr = q_rows + (size_t) r * (size_t) heads * (size_t) dim;
    const float* const wr = w_rows + (size_t) r * (size_t) heads;
    float qreg[4][4], wreg[4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        if (h < heads) {
            wreg[h] = wr[h] * wscale;
            const float* const qh = qr + (size_t) h * (size_t) dim + lane * 4;
            qreg[h][0] = qh[0]; qreg[h][1] = qh[1]; qreg[h][2] = qh[2]; qreg[h][3] = qh[3];
        } else {
            wreg[h] = 0.f;
            qreg[h][0] = qreg[h][1] = qreg[h][2] = qreg[h][3] = 0.f;
        }
    }
    for (int base = 0; base < nkeys; base += 8) {
        const int j = base + wid;
        if (j < nkeys) {
            const uint16_t* const krow = kc + (size_t) j * (size_t) dim + lane * 4;
            const __half2 h0 = *reinterpret_cast<const __half2*>(krow);
            const __half2 h1 = *reinterpret_cast<const __half2*>(krow + 2);
            const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
            const float kf[4] = {f0.x, f0.y, f1.x, f1.y};
            float total = 0.f;
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                if (h < heads) {
                    float d = qreg[h][0] * kf[0] + qreg[h][1] * kf[1] + qreg[h][2] * kf[2] + qreg[h][3] * kf[3];
                    d = warp_sum(d);
                    total += fmaxf(d, 0.f) * wreg[h];
                }
            }
            if (lane == 0) sc[j] = total;
        }
    }
    __syncthreads();

    uint32_t prefix = 0, mask = 0;
    int remaining = top;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        for (int j = tid; j < nkeys; j += 256) {
            const uint32_t key = ordered_key(sc[j]);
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
            s_bin = chosen_bin;
        }
        __syncthreads();
        prefix |= (uint32_t) s_bin << shift;
        mask |= 0xffu << shift;
    }
    const uint32_t threshold = prefix;
    // count strictly-greater keys (warp reduce into warp_sums)
    int strict_cnt = 0;
    for (int j = tid; j < nkeys; j += 256)
        if (ordered_key(sc[j]) > threshold) ++strict_cnt;
    strict_cnt = warp_sum(strict_cnt);
    if (lane == 0) warp_sums[wid] = strict_cnt;
    __syncthreads();
    int n_strict = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) n_strict += warp_sums[w];
    __syncthreads();
    const int need = top - n_strict;
    // write the selected keys in ascending key order, ties taking the lowest indices
    int filled = 0, ties_seen = 0;
    for (int base = 0; base < nkeys; base += 256) {
        const int j = base + tid;
        const uint32_t key = j < nkeys ? ordered_key(sc[j]) : 0u;
        const bool strict = j < nkeys && key > threshold;
        const bool tie = j < nkeys && key == threshold;
        const int tpack = block_scan_inclusive(tie ? 1 : 0, tid, warp_sums);
        const int tie_rank = ties_seen + (tpack & 0xffff) - (tie ? 1 : 0);
        const int tie_total = tpack >> 16;
        const bool take_tie = tie && tie_rank < need;
        const bool sel = strict || take_tie;
        const int spack = block_scan_inclusive(sel ? 1 : 0, tid, warp_sums);
        const int sel_total = spack >> 16;
        if (sel) sel_row[filled + (spack & 0xffff) - 1] = j;
        filled += sel_total;
        ties_seen += tie_total;
    }
    if (tid == 0) sel_n[r] = top;
}

}  // namespace

__global__ void moe_sum_add_kernel(const float* __restrict__ down, const int32_t* __restrict__ tok_use,
                                   const float* __restrict__ tok_w, float* __restrict__ out, int used, int width) {
    const int t = blockIdx.x;
    for (int col = threadIdx.x; col < width; col += blockDim.x) {
        float acc = 0.f;
        for (int k = 0; k < used; ++k) {
            const int u = tok_use[(size_t) t * used + k];
            acc += tok_w[(size_t) t * used + k] * down[(size_t) u * width + col];
        }
        out[(size_t) t * width + col] += acc;
    }
}

void nemochonk_moe_sum_add(const float* down, const int32_t* tok_use, const float* tok_w, float* out, int tokens,
                           int used, int width, void* stream) {
    if (tokens <= 0 || used <= 0 || width <= 0) return;
    moe_sum_add_kernel<<<tokens, 256, 0, cs(stream)>>>(down, tok_use, tok_w, out, used, width);
    ck("nemochonk_moe_sum_add");
}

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
    if (updates != 3) throw std::invalid_argument("gdp_layer: exactly 3 householder updates are supported");
    gdp_layer_kernel<<<heads, 256, 0, cs(stream)>>>(q_proj, k_proj, v_proj, alpha, beta, conv_w, a, dt_b, gate_proj,
                                                    ssm_norm, conv_state, rec_state, out, rows, heads, updates, rms_eps,
                                                    has_decay_min, decay_min);
    ck("gdp_layer");
}

void nemochonk_attend(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, const int32_t* sel,
                      const int32_t* sel_n, int sel_stride, int64_t pos, int rows, float* out, int dim, int n_head,
                      float scale, void* stream) {
    if (rows <= 0) return;
    if (dim % 32 != 0 || dim > 256 || n_head % 2 != 0 || n_head > 16)
        throw std::invalid_argument("nemochonk_attend: dim must be a multiple of 32 up to 256 and heads even up to 16");
    switch (dim / 32) {
#define NEMO_ATTN_CASE(N)                                                                                       \
    case N:                                                                                                     \
        nemochonk_attend_kernel<N><<<rows, 256, 0, cs(stream)>>>(q, k_cache, v_cache, sel, sel_n, sel_stride,  \
                                                                  pos, rows, out, dim, n_head, scale);           \
        break;
        NEMO_ATTN_CASE(1)
        NEMO_ATTN_CASE(2)
        NEMO_ATTN_CASE(3)
        NEMO_ATTN_CASE(4)
        NEMO_ATTN_CASE(5)
        NEMO_ATTN_CASE(6)
        NEMO_ATTN_CASE(7)
        NEMO_ATTN_CASE(8)
#undef NEMO_ATTN_CASE
        default: break;
    }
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

void nemochonk_idx_select_rows(const float* q_rows, const float* w_rows, const uint16_t* k_cache, float* score_ws,
                               int32_t* sel_rows, int32_t* sel_n, int rows, int64_t base_pos, int top_k, int dim,
                               int heads, float wscale, int sel_stride, int score_stride, void* stream) {
    if (rows <= 0) return;
    if (base_pos < 0 || dim != 128 || heads <= 0 || heads > 4 || sel_stride < top_k || score_stride <= 0)
        throw std::invalid_argument("nemochonk_idx_select_rows: invalid geometry");
    idx_select_rows_kernel<<<rows, 256, 0, cs(stream)>>>(q_rows, w_rows, k_cache, score_ws, sel_rows, sel_n, rows,
                                                          base_pos, top_k, dim, heads, wscale, sel_stride,
                                                          score_stride);
    ck("nemochonk_idx_select_rows");
}

}  // namespace strata::poly

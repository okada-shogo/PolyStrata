// src/poly/nemochonk_kernels.cu - NemoChonk's kernels: static hyper-connections, relu^2 clamped rows, the gated
// delta-product (GDP) recurrence, causal DSA attention and the lightning indexer selection.
#include "strata/poly/nemochonk_kernels.hpp"

#include "strata/poly/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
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

__device__ __forceinline__ float group16_sum(float x) {
    x += __shfl_xor_sync(0xffffffffu, x, 1);
    x += __shfl_xor_sync(0xffffffffu, x, 2);
    x += __shfl_xor_sync(0xffffffffu, x, 4);
    x += __shfl_xor_sync(0xffffffffu, x, 8);
    return x;
}

// ---- GDP in four launches: conv+norm per (row, head) (parallel over rows), conv-state writeback,
// barrier-free column recurrence (4 blocks a head, 16 columns each, 16 lanes a column), and the output RMS norm.
__device__ __forceinline__ float gdp_conv_at(const float* __restrict__ xp, const float* __restrict__ st,
                                             const float* __restrict__ w, int row, int stride) {
    const float xm3 = row >= 3 ? xp[(size_t) (row - 3) * stride] : st[row];
    const float xm2 = row >= 2 ? xp[(size_t) (row - 2) * stride] : st[row + 1];
    const float xm1 = row >= 1 ? xp[(size_t) (row - 1) * stride] : st[row + 2];
    const float x = xp[(size_t) row * stride];
    return xm3 * w[0] + xm2 * w[1] + xm1 * w[2] + x * w[3];
}

__global__ void gdp_prep_kernel(const float* __restrict__ q_proj, const float* __restrict__ k_proj,
                                const float* __restrict__ v_proj, const float* __restrict__ alpha,
                                const float* __restrict__ beta, const float* __restrict__ conv_w,
                                const float* __restrict__ a_w, const float* __restrict__ dt_b,
                                const float* __restrict__ conv_state, float* __restrict__ qn,
                                float* __restrict__ kn, float* __restrict__ vn, float* __restrict__ beta_sig,
                                float* __restrict__ decay_out, int rows, int heads, bool has_decay_min,
                                float decay_min) {
    constexpr int D = 128, V = 64, UPD = 3;
    const int row = blockIdx.x, head = blockIdx.y;
    if (row >= rows || head >= heads) return;
    const int tid = threadIdx.x;
    const int q_width = heads * D, k_width = UPD * q_width, v_width = UPD * heads * V;
    const int gate_width = heads * V, beta_width = UPD * heads;
    __shared__ float red[8];
    if (tid < UPD * V) {
        const int u = tid / V, vc = tid - u * V;
        const int c = q_width + UPD * q_width + u * heads * V + head * V + vc;
        const float* const vp = v_proj + u * heads * V + head * V + vc;
        const float y = gdp_conv_at(vp, conv_state + (size_t) c * 3, conv_w + (size_t) c * 4, row, v_width);
        vn[(size_t) row * v_width + u * heads * V + head * V + vc] = silu(y);
    }
    float qval = 0.f;
    if (tid < D) {
        const int c = head * D + tid;
        const float y = gdp_conv_at(q_proj + head * D + tid, conv_state + (size_t) c * 3, conv_w + (size_t) c * 4,
                                    row, q_width);
        qval = silu(y);
    }
    const float qss = block_sum(qval * qval, red);
    if (tid < D) qn[(size_t) row * q_width + head * D + tid] = qval * rsqrtf(qss + 1e-6f);
#pragma unroll
    for (int u = 0; u < UPD; ++u) {
        float kraw = 0.f;
        if (tid < D) {
            const int c = q_width + u * q_width + head * D + tid;
            const float y = gdp_conv_at(k_proj + (size_t) u * q_width + head * D + tid,
                                        conv_state + (size_t) c * 3, conv_w + (size_t) c * 4, row, k_width);
            kraw = silu(y);
        }
        const float kss = block_sum(kraw * kraw, red);
        if (tid < D)
            kn[(size_t) row * k_width + (size_t) u * q_width + head * D + tid] = kraw * rsqrtf(kss + 1e-6f);
    }
    if (tid < UPD) {
        const float b = beta[(size_t) row * beta_width + tid * heads + head];
        beta_sig[((size_t) row * heads + head) * UPD + tid] = 1.0f / (1.0f + expf(-b));
    }
    if (tid == 0) {
        const float al = alpha[(size_t) row * heads + head] + dt_b[head];
        const float sp = al > 20.0f ? al : log1pf(expf(al));
        float g = sp * a_w[head];
        if (has_decay_min) g = fminf(fmaxf(g, decay_min), 0.0f);
        decay_out[(size_t) row * heads + head] = expf(g);
    }
}

__global__ void gdp_state_kernel(const float* __restrict__ q_proj, const float* __restrict__ k_proj,
                                 const float* __restrict__ v_proj, float* __restrict__ conv_state, int rows,
                                 int q_width, int k_width, int v_width) {
    const int total = q_width + k_width + v_width;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= total || rows <= 0) return;
    const float* base;
    int stride, off;
    if (c < q_width) {
        base = q_proj;
        stride = q_width;
        off = c;
    } else if (c < q_width + k_width) {
        base = k_proj;
        stride = k_width;
        off = c - q_width;
    } else {
        base = v_proj;
        stride = v_width;
        off = c - q_width - k_width;
    }
    float* const st = conv_state + (size_t) c * 3;
    float nv[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int rr = rows - 3 + j;
        nv[j] = rr >= 0 ? base[(size_t) rr * stride + off] : st[3 + rr];
    }
    st[0] = nv[0];
    st[1] = nv[1];
    st[2] = nv[2];
}

__global__ void gdp_rec_kernel(const float* __restrict__ qn, const float* __restrict__ kn,
                               const float* __restrict__ vn, const float* __restrict__ beta_sig,
                               const float* __restrict__ decay_in, const float* __restrict__ gate_proj,
                               float* __restrict__ rec_state, float* __restrict__ out, int rows, int heads) {
    constexpr int D = 128, V = 64, UPD = 3, CB = 16;
    const int head = blockIdx.x >> 2, cblk = blockIdx.x & 3;
    if (head >= heads) return;
    const int tid = threadIdx.x;
    const int col_local = tid >> 4;
    const int part = tid & 15;
    const int col = cblk * CB + col_local;
    const int q_width = heads * D, k_width = UPD * q_width, v_width = UPD * heads * V,
              gate_width = heads * V;
    const float scale = 1.0f / sqrtf((float) D);
    float st[8];
#pragma unroll
    for (int j = 0; j < 8; ++j)
        st[j] = rec_state[(size_t) head * V * D + (size_t) col * D + j * 16 + part];
    for (int row = 0; row < rows; ++row) {
        const float dec = decay_in[(size_t) row * heads + head];
        const float* const bsp = beta_sig + ((size_t) row * heads + head) * UPD;
#pragma unroll
        for (int u = 0; u < UPD; ++u) {
            const float* const kp = kn + (size_t) row * k_width + (size_t) u * q_width + head * D;
            float kk[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) kk[j] = kp[j * 16 + part];
            const float a0 = st[0] * kk[0] + st[1] * kk[1] + st[2] * kk[2] + st[3] * kk[3];
            const float a1 = st[4] * kk[4] + st[5] * kk[5] + st[6] * kk[6] + st[7] * kk[7];
            const float kv = group16_sum(a0 + a1);
            const float decay = u == 0 ? dec : 1.0f;
            const float sv = vn[(size_t) row * v_width + (size_t) u * heads * V + head * V + col];
            const float delta = (sv - decay * kv) * bsp[u];
#pragma unroll
            for (int j = 0; j < 8; ++j) st[j] = decay * st[j] + kk[j] * delta;
        }
        const float* const qp = qn + (size_t) row * q_width + head * D;
        float qq[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) qq[j] = qp[j * 16 + part];
        const float d0 = st[0] * qq[0] + st[1] * qq[1] + st[2] * qq[2] + st[3] * qq[3];
        const float d1 = st[4] * qq[4] + st[5] * qq[5] + st[6] * qq[6] + st[7] * qq[7];
        const float dotq = group16_sum(d0 + d1);
        if (part == 0) {
            const float raw = dotq * scale;
            const float gv = gate_proj[(size_t) row * gate_width + head * V + col];
            out[(size_t) row * gate_width + head * V + col] = raw * silu(gv);
        }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j)
        rec_state[(size_t) head * V * D + (size_t) col * D + j * 16 + part] = st[j];
}

// The same recurrence with each block's current row staged in shared memory once for all 8 warps (16 columns of one
// head share the head's k/q/v/beta/decay; previously every warp loaded them from global memory itself) and the next
// row prefetched into registers while the current row computes, hiding global-load latency behind the serial chain.
__device__ __forceinline__ float gdp_rec_row_load(const float* __restrict__ qn, const float* __restrict__ kn,
                                                  const float* __restrict__ vn, const float* __restrict__ beta_sig,
                                                  const float* __restrict__ decay_in, int row, int head, int cblk,
                                                  int heads, int idx) {
    const int q_width = heads * 128, k_width = 3 * q_width, v_width = 3 * heads * 64;
    if (idx < 128) return qn[(size_t) row * q_width + head * 128 + idx];
    idx -= 128;
    if (idx < 384) {
        const int u = idx >> 7, d = idx & 127;
        return kn[(size_t) row * k_width + (size_t) u * q_width + head * 128 + d];
    }
    idx -= 384;
    if (idx < 48) {
        const int u = idx >> 4, c = idx & 15;
        return vn[(size_t) row * v_width + (size_t) u * heads * 64 + head * 64 + cblk * 16 + c];
    }
    idx -= 48;
    if (idx < 3) return beta_sig[((size_t) row * heads + head) * 3 + idx];
    return decay_in[(size_t) row * heads + head];
}

__global__ void gdp_rec_shared_kernel(const float* __restrict__ qn, const float* __restrict__ kn,
                                      const float* __restrict__ vn, const float* __restrict__ beta_sig,
                                      const float* __restrict__ decay_in, const float* __restrict__ gate_proj,
                                      float* __restrict__ rec_state, float* __restrict__ out, int rows, int heads) {
    constexpr int D = 128, V = 64, UPD = 3, CB = 16, kRowFloats = 564;
    __shared__ float sbuf[2][576];
    const int head = blockIdx.x >> 2, cblk = blockIdx.x & 3;
    if (head >= heads) return;
    const int tid = threadIdx.x;
    const int col_local = tid >> 4, part = tid & 15;
    const int col = cblk * CB + col_local;
    const int q_width = heads * D, k_width = UPD * q_width, v_width = UPD * heads * V,
              gate_width = heads * V;
    const float scale = 1.0f / sqrtf((float) D);
    float st[8];
#pragma unroll
    for (int j = 0; j < 8; ++j)
        st[j] = rec_state[(size_t) head * V * D + (size_t) col * D + j * 16 + part];
    float r[3];
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int idx = tid + i * 256;
        r[i] = idx < kRowFloats ? gdp_rec_row_load(qn, kn, vn, beta_sig, decay_in, 0, head, cblk, heads, idx) : 0.f;
        if (idx < kRowFloats) sbuf[0][idx] = r[i];
    }
    __syncthreads();
    for (int row = 0; row < rows; ++row) {
        const int cur = row & 1;
        const bool more = row + 1 < rows;
        if (more) {
#pragma unroll
            for (int i = 0; i < 3; ++i) {
                const int idx = tid + i * 256;
                r[i] = idx < kRowFloats
                           ? gdp_rec_row_load(qn, kn, vn, beta_sig, decay_in, row + 1, head, cblk, heads, idx)
                           : 0.f;
            }
        }
        const float dec = sbuf[cur][563];
#pragma unroll
        for (int u = 0; u < UPD; ++u) {
            const float* const kp = &sbuf[cur][128 + u * 128];
            float kk[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) kk[j] = kp[j * 16 + part];
            const float a0 = st[0] * kk[0] + st[1] * kk[1] + st[2] * kk[2] + st[3] * kk[3];
            const float a1 = st[4] * kk[4] + st[5] * kk[5] + st[6] * kk[6] + st[7] * kk[7];
            const float kv = group16_sum(a0 + a1);
            const float decay = u == 0 ? dec : 1.0f;
            const float sv = sbuf[cur][512 + u * 16 + col_local];
            const float bsu = sbuf[cur][560 + u];
            const float delta = (sv - decay * kv) * bsu;
#pragma unroll
            for (int j = 0; j < 8; ++j) st[j] = decay * st[j] + kk[j] * delta;
        }
        const float* const qp = &sbuf[cur][0];
        float qq[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) qq[j] = qp[j * 16 + part];
        const float d0 = st[0] * qq[0] + st[1] * qq[1] + st[2] * qq[2] + st[3] * qq[3];
        const float d1 = st[4] * qq[4] + st[5] * qq[5] + st[6] * qq[6] + st[7] * qq[7];
        const float dotq = group16_sum(d0 + d1);
        if (part == 0) {
            const float raw = dotq * scale;
            const float gv = gate_proj[(size_t) row * gate_width + head * V + col];
            out[(size_t) row * gate_width + head * V + col] = raw * silu(gv);
        }
        if (more) {
#pragma unroll
            for (int i = 0; i < 3; ++i) {
                const int idx = tid + i * 256;
                if (idx < kRowFloats) sbuf[cur ^ 1][idx] = r[i];
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 8; ++j)
        rec_state[(size_t) head * V * D + (size_t) col * D + j * 16 + part] = st[j];
}

// One warp a value column (32 lanes x 4 state values): twice the warps of the 16-lane form, so more of the serial
// row loop's load and shuffle latency is hidden across columns, with half the state registers a thread.
__global__ void gdp_rec_warp_kernel(const float* __restrict__ qn, const float* __restrict__ kn,
                                    const float* __restrict__ vn, const float* __restrict__ beta_sig,
                                    const float* __restrict__ decay_in, const float* __restrict__ gate_proj,
                                    float* __restrict__ rec_state, float* __restrict__ out, int rows, int heads) {
    constexpr int D = 128, V = 64, UPD = 3, CB = 8;
    constexpr int BPH = V / CB;
    const int head = blockIdx.x / BPH;
    const int cblk = blockIdx.x - head * BPH;
    if (head >= heads) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int col = cblk * CB + warp;
    const int q_width = heads * D, k_width = UPD * q_width, v_width = UPD * heads * V,
              gate_width = heads * V;
    const float scale = 1.0f / sqrtf((float) D);
    float st[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
        st[j] = rec_state[(size_t) head * V * D + (size_t) col * D + j * 32 + lane];
    for (int row = 0; row < rows; ++row) {
        const float dec = decay_in[(size_t) row * heads + head];
        const float* const bsp = beta_sig + ((size_t) row * heads + head) * UPD;
#pragma unroll
        for (int u = 0; u < UPD; ++u) {
            const float* const kp = kn + (size_t) row * k_width + (size_t) u * q_width + head * D;
            float kk[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) kk[j] = kp[j * 32 + lane];
            float d = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) d += st[j] * kk[j];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
            const float decay = u == 0 ? dec : 1.0f;
            const float sv = vn[(size_t) row * v_width + (size_t) u * heads * V + head * V + col];
            const float delta = (sv - decay * d) * bsp[u];
#pragma unroll
            for (int j = 0; j < 4; ++j) st[j] = decay * st[j] + kk[j] * delta;
        }
        const float* const qp = qn + (size_t) row * q_width + head * D;
        float qq[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) qq[j] = qp[j * 32 + lane];
        float dq = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) dq += st[j] * qq[j];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) dq += __shfl_xor_sync(0xffffffffu, dq, o);
        if (lane == 0) {
            const float raw = dq * scale;
            const float gv = gate_proj[(size_t) row * gate_width + head * V + col];
            out[(size_t) row * gate_width + head * V + col] = raw * silu(gv);
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
        rec_state[(size_t) head * V * D + (size_t) col * D + j * 32 + lane] = st[j];
}

// v2 GDP prep: channel-parallel conv4 scan over row chunks (a thread keeps its channel's 3-sample window in
// registers and reads each input row once), then a warp-per-128-vector L2 norm of q/k, and a tiny per-(row, head)
// beta/decay kernel.  The v1 prep ran one 256-thread block per (row, head) and read every projection row four times.
template <int CHUNK>
__global__ void gdp_conv_scan_kernel(const float* __restrict__ q_proj, const float* __restrict__ k_proj,
                                     const float* __restrict__ v_proj, const float* __restrict__ conv_w,
                                     const float* __restrict__ conv_state, float* __restrict__ qn,
                                     float* __restrict__ kn, float* __restrict__ vn, int rows, int q_width,
                                     int k_width, int v_width) {
    const int total = q_width + k_width + v_width;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= total) return;
    const int r0 = blockIdx.y * CHUNK;
    if (r0 >= rows) return;
    const float* src;
    float* dst;
    int stride;
    if (c < q_width) {
        src = q_proj + c;
        dst = qn + c;
        stride = q_width;
    } else if (c < q_width + k_width) {
        src = k_proj + (c - q_width);
        dst = kn + (c - q_width);
        stride = k_width;
    } else {
        src = v_proj + (c - q_width - k_width);
        dst = vn + (c - q_width - k_width);
        stride = v_width;
    }
    const float* const w = conv_w + (size_t) c * 4;
    float p3, p2, p1;
    if (r0 == 0) {
        const float* const st = conv_state + (size_t) c * 3;
        p3 = st[0];
        p2 = st[1];
        p1 = st[2];
    } else {
        p3 = src[(size_t) (r0 - 3) * stride];
        p2 = src[(size_t) (r0 - 2) * stride];
        p1 = src[(size_t) (r0 - 1) * stride];
    }
    const int n = rows - r0 < CHUNK ? rows - r0 : CHUNK;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    for (int i = 0; i < n; ++i) {
        const float x = src[(size_t) (r0 + i) * stride];
        const float y = p3 * w0 + p2 * w1 + p1 * w2 + x * w3;
        dst[(size_t) (r0 + i) * stride] = silu(y);
        p3 = p2;
        p2 = p1;
        p1 = x;
    }
}

__global__ void gdp_qk_norm_kernel(float* __restrict__ qn, float* __restrict__ kn, int rows, int q_width,
                                   int k_width) {
    const int nq = q_width / 128, nk = k_width / 128;
    const int per_row = nq + nk;
    const int vec = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (vec >= rows * per_row) return;
    const int lane = threadIdx.x & 31;
    const int row = vec / per_row;
    const int vid = vec - row * per_row;
    float* const p = vid < nq ? qn + (size_t) row * q_width + (size_t) vid * 128
                              : kn + (size_t) row * k_width + (size_t) (vid - nq) * 128;
    const int d = lane * 4;
    float4 v = *reinterpret_cast<const float4*>(p + d);
    float ss = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float inv = rsqrtf(ss + 1e-6f);
    v.x *= inv;
    v.y *= inv;
    v.z *= inv;
    v.w *= inv;
    *reinterpret_cast<float4*>(p + d) = v;
}

__global__ void gdp_head_params_kernel(const float* __restrict__ alpha, const float* __restrict__ beta,
                                       const float* __restrict__ a_w, const float* __restrict__ dt_b,
                                       float* __restrict__ beta_sig, float* __restrict__ decay_out, int rows, int heads,
                                       bool has_decay_min, float decay_min) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * heads) return;
    const int row = idx / heads, head = idx - row * heads;
    const float* const bp = beta + (size_t) row * 3 * heads + head;
    float* const sp = beta_sig + (size_t) idx * 3;
#pragma unroll
    for (int u = 0; u < 3; ++u) sp[u] = 1.0f / (1.0f + expf(-bp[u * heads]));
    const float al = alpha[(size_t) idx] + dt_b[head];
    const float spv = al > 20.0f ? al : log1pf(expf(al));
    float g = spv * a_w[head];
    if (has_decay_min) g = fminf(fmaxf(g, decay_min), 0.0f);
    decay_out[(size_t) idx] = expf(g);
}

// Output RMS norm of one (row, head): 64 threads, the two warp sums in the original block_sum's order.
__global__ void gdp_norm_kernel(float* __restrict__ out, const float* __restrict__ ssm_norm, int rows, int heads,
                                float rms_eps) {
    const int row_head = blockIdx.x;
    const int head = row_head % heads;
    const int row = row_head / heads;
    const int tid = threadIdx.x;
    const int gate_width = heads * 64;
    float* const p = out + (size_t) row * gate_width + head * 64;
    __shared__ float part[2];
    const float x = p[tid];
    const float w = warp_sum(x * x);
    if ((tid & 31) == 0) part[tid >> 5] = w;
    __syncthreads();
    const float ss = part[0] + part[1];
    p[tid] = x * rsqrtf(ss / 64.0f + rms_eps) * ssm_norm[head * 64 + tid];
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
            float d0 = 0.f, d1 = 0.f;
            if (a0) {
#pragma unroll
                for (int k = 0; k < NV; ++k) d0 += q0[k] * kvv[k];
            }
            if (a1) {
#pragma unroll
                for (int k = 0; k < NV; ++k) d1 += q1[k] * kvv[k];
            }
            // Interleave the two heads' shuffle chains so one head's dot latency hides the other's.
            if (a0 && a1) {
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    d0 += __shfl_xor_sync(0xffffffffu, d0, o);
                    d1 += __shfl_xor_sync(0xffffffffu, d1, o);
                }
            } else if (a0) {
                for (int o = 16; o > 0; o >>= 1) d0 += __shfl_xor_sync(0xffffffffu, d0, o);
            } else if (a1) {
                for (int o = 16; o > 0; o >>= 1) d1 += __shfl_xor_sync(0xffffffffu, d1, o);
            }
            if (a0) {
                const float sc = d0 * scale;
                if (sc > m0) {
                    const float alpha = expf(m0 - sc);
                    l0 = l0 * alpha + 1.0f;
#pragma unroll
                    for (int k = 0; k < NV; ++k) acc0[k] = acc0[k] * alpha + vvv[k];
                    m0 = sc;
                } else {
                    const float pv = expf(sc - m0);
                    l0 += pv;
#pragma unroll
                    for (int k = 0; k < NV; ++k) acc0[k] += pv * vvv[k];
                }
            }
            if (a1) {
                const float sc = d1 * scale;
                if (sc > m1) {
                    const float alpha = expf(m1 - sc);
                    l1 = l1 * alpha + 1.0f;
#pragma unroll
                    for (int k = 0; k < NV; ++k) acc1[k] = acc1[k] * alpha + vvv[k];
                    m1 = sc;
                } else {
                    const float pv = expf(sc - m1);
                    l1 += pv;
#pragma unroll
                    for (int k = 0; k < NV; ++k) acc1[k] += pv * vvv[k];
                }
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

// Split-key attention for few query rows (decode/verify): block (t, sp) computes a partial online-softmax state over
// key slice sp of token t's keys; the merge kernel combines the splits per (token, head).
template <int NV>
__global__ void nemochonk_attend_split_kernel(const float* __restrict__ q, const uint16_t* __restrict__ kc,
                                              const uint16_t* __restrict__ vc, const int32_t* __restrict__ sel,
                                              const int32_t* __restrict__ sel_n, int sel_stride, int64_t pos,
                                              int rows, int dim, int n_head, float scale, int splits,
                                              float* __restrict__ scratch) {
    constexpr int kStride = 258;
    const int t = blockIdx.x, sp = blockIdx.y;
    if (t >= rows || sp >= splits) return;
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
    const int per = (nkeys + splits - 1) / splits;
    const int kb = sp * per, ke = kb + per < nkeys ? kb + per : nkeys;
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
    for (int tile0 = kb; tile0 < ke; tile0 += kAttnTile) {
        const int tkeys = ke - tile0 < kAttnTile ? ke - tile0 : kAttnTile;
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
                if (sc > m0) {
                    const float alpha = expf(m0 - sc);
                    l0 = l0 * alpha + 1.0f;
#pragma unroll
                    for (int k = 0; k < NV; ++k) acc0[k] = acc0[k] * alpha + vvv[k];
                    m0 = sc;
                } else {
                    const float pv = expf(sc - m0);
                    l0 += pv;
#pragma unroll
                    for (int k = 0; k < NV; ++k) acc0[k] += pv * vvv[k];
                }
            }
            if (a1) {
                float d = 0.f;
#pragma unroll
                for (int k = 0; k < NV; ++k) d += q1[k] * kvv[k];
                for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
                const float sc = d * scale;
                if (sc > m1) {
                    const float alpha = expf(m1 - sc);
                    l1 = l1 * alpha + 1.0f;
#pragma unroll
                    for (int k = 0; k < NV; ++k) acc1[k] = acc1[k] * alpha + vvv[k];
                    m1 = sc;
                } else {
                    const float pv = expf(sc - m1);
                    l1 += pv;
#pragma unroll
                    for (int k = 0; k < NV; ++k) acc1[k] += pv * vvv[k];
                }
            }
        }
        __syncthreads();
    }
    float* const base0 = scratch + (((size_t) t * splits + sp) * 16 + h0) * kStride;
    float* const base1 = scratch + (((size_t) t * splits + sp) * 16 + h1) * kStride;
    if (a0) {
#pragma unroll
        for (int k = 0; k < NV; ++k) base0[k * 32 + lane] = acc0[k];
        if (lane == 0) {
            base0[256] = m0;
            base0[257] = l0;
        }
    }
    if (a1) {
#pragma unroll
        for (int k = 0; k < NV; ++k) base1[k * 32 + lane] = acc1[k];
        if (lane == 0) {
            base1[256] = m1;
            base1[257] = l1;
        }
    }
}

template <int NV>
__global__ void nemochonk_attend_merge_kernel(const float* __restrict__ scratch, int splits, float* __restrict__ out,
                                              int rows, int dim, int n_head) {
    constexpr int kStride = 258;
    const int t = blockIdx.x;
    if (t >= rows) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int hs[2] = {warp * 2, warp * 2 + 1};
    for (int hi = 0; hi < 2; ++hi) {
        const int h = hs[hi];
        if (h >= n_head) continue;
        const float* const units = scratch + ((size_t) t * splits * 16 + h) * kStride;
        float mg = -INFINITY;
        for (int s = 0; s < splits; ++s) mg = fmaxf(mg, units[(size_t) s * 16 * kStride + 256]);
        float lg = 0.f, acc[NV] = {};
        if (mg > -INFINITY) {
            for (int s = 0; s < splits; ++s) {
                const float* const base = units + (size_t) s * 16 * kStride;
                const float ms = base[256];
                const float sc = ms > -INFINITY ? expf(ms - mg) : 0.f;
                lg += base[257] * sc;
#pragma unroll
                for (int k = 0; k < NV; ++k) acc[k] += base[k * 32 + lane] * sc;
            }
        }
        const float inv = lg > 0.f ? 1.0f / lg : 0.f;
#pragma unroll
        for (int k = 0; k < NV; ++k) out[((size_t) t * n_head + h) * dim + k * 32 + lane] = acc[k] * inv;
    }
}

// Tensor-core causal attention for prompt batches (dim 256, 16 query heads, one KV head): two query tokens a block,
// 8 warps, WMMA fp16 multiply with fp32 accumulation, two passes over the keys (pass 1 finds each head's max score,
// pass 2 recomputes scores, forms P = exp(s - max) in fp16, accumulates P * V into output fragments across key tiles
// and sums l; final O / l).  Avoids the online-softmax accumulator rescaling of the warp kernel by knowing the
// global max first; shared K/V tiles are shared by both tokens.  Selected-key calls keep the warp kernel.
struct NemochonkAttnTfShared {
    __half q[2][16][256];        // 16384 B
    __half kv[32][256];          // 16384 B: K then V of the current 32-key tile
    float part[2][2][16][32];    // 8192 B: K-split partial scores [token][half][head][key]
    __half ph[2][16][32];        // 2048 B: exp(s - max) as half for P * V
    float sm[2][16];             // running max per (token, head)
    float sl[2][16];             // running sum of exp(s - max) per (token, head)
};

__device__ __forceinline__ float attn_warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float attn_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ void attn_load_kv_tile(__half (*kv)[256], const uint16_t* cache, int tile0, int lim,
                                                  int tid) {
    // 32 keys x 256 halves = 4096 half2; 256 threads copy 16 half2 each (coalesced), clamping the last partial tile.
    const int maxkey = lim - 1;
    for (int e = tid; e < 4096; e += 256) {
        const int kk = e >> 7;               // 0..31
        const int d2 = (e & 127) * 2;        // halves offset
        const int key = tile0 + kk < lim ? tile0 + kk : maxkey;
        const uint16_t* src = cache + (size_t) key * 256 + d2;
        *reinterpret_cast<__half2*>(&kv[kk][d2]) = *reinterpret_cast<const __half2*>(src);
    }
}

__global__ void __launch_bounds__(256) nemochonk_attend_tf_kernel(
    const float* __restrict__ q, const uint16_t* __restrict__ kc, const uint16_t* __restrict__ vc, int rows, int64_t pos,
    float* __restrict__ out, float scale) {
    using namespace nvcuda;
    __shared__ NemochonkAttnTfShared sh;
    const int t0 = blockIdx.x * 2;
    const int t1 = t0 + 1;
    const bool active1 = t1 < rows;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const int lim0 = pos + t0 + 1;
    const int lim1 = pos + (active1 ? t1 : t0) + 1;
    const int lims[2] = {lim0, lim1};
    // Load Q for both tokens as half (rows: head 0..15, dim 0..255).
    for (int tok = 0; tok < 2; ++tok) {
        const int t = tok == 0 ? t0 : (active1 ? t1 : t0);
        for (int i = tid; i < 16 * 256; i += 256) {
            const int h = i >> 8, d = i & 255;
            const float v = tok == 0 || active1 ? q[((size_t) t * 16 + h) * 256 + d] : 0.f;
            sh.q[tok][h][d] = __float2half(v);
        }
    }
    for (int i = tid; i < 2 * 16; i += 256) {
        sh.sm[i >> 4][i & 15] = -INFINITY;
        sh.sl[i >> 4][i & 15] = 0.f;
    }
    __syncthreads();

    // QK partials for one 32-key tile: warp w -> token w>>2, key half (w>>1)&1, K-dim half w&1.
    const int qk_tok = wid >> 2, qk_kt = (wid >> 1) & 1, qk_kh = wid & 1;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> aq;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> bk;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> sacc;
    auto compute_qk = [&]() {
        wmma::fill_fragment(sacc, 0.f);
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int kdim = qk_kh * 128 + ks * 16;
            wmma::load_matrix_sync(aq, &sh.q[qk_tok][0][kdim], 256);
            wmma::load_matrix_sync(bk, &sh.kv[qk_kt * 16][kdim], 256);
            wmma::mma_sync(sacc, aq, bk, sacc);
        }
        wmma::store_matrix_sync(&sh.part[qk_tok][qk_kh][0][qk_kt * 16], sacc, 32, wmma::mem_row_major);
    };

    // Pass 1: per-head max score over all causal keys.
    for (int tile0 = 0; tile0 < lim1; tile0 += 32) {
        attn_load_kv_tile(sh.kv, kc, tile0, lim1, tid);
        __syncthreads();
        compute_qk();
        __syncthreads();
        // 8 warps x 4 (token, head) rows; lane l holds key tile0 + l.
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = wid * 4 + i;
            const int tok = row >> 4, h = row & 15;
            const int j = tile0 + lane;
            float s = 0.f;
            if (j < lims[tok]) s = (sh.part[tok][0][h][lane] + sh.part[tok][1][h][lane]) * scale;
            else s = -INFINITY;
            const float tm = attn_warp_max(s);
            if (lane == 0 && tm > sh.sm[tok][h]) sh.sm[tok][h] = tm;
        }
        __syncthreads();
    }

    // Pass 2: scores -> P (half), row sum l, and output fragments accum P * V.
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> oacc[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) wmma::fill_fragment(oacc[i], 0.f);
    const int pv_tok = wid >> 2;
    const int pv_dt0 = (wid & 3) * 4;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> ap;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bv;
    for (int tile0 = 0; tile0 < lim1; tile0 += 32) {
        attn_load_kv_tile(sh.kv, kc, tile0, lim1, tid);
        __syncthreads();
        compute_qk();
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = wid * 4 + i;
            const int tok = row >> 4, h = row & 15;
            const int j = tile0 + lane;
            float p = 0.f;
            if (j < lims[tok]) {
                const float s = (sh.part[tok][0][h][lane] + sh.part[tok][1][h][lane]) * scale;
                p = expf(s - sh.sm[tok][h]);
            }
            sh.ph[tok][h][lane] = __float2half(p);
            const float ls = attn_warp_sum(p);
            if (lane == 0) sh.sl[tok][h] += ls;
        }
        __syncthreads();
        attn_load_kv_tile(sh.kv, vc, tile0, lim1, tid);
        __syncthreads();
        // Output fragments: warp's token x four 16-dim tiles, two 16-key k-steps of this 32-key supertile.
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            wmma::load_matrix_sync(ap, &sh.ph[pv_tok][0][ks * 16], 32);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int dt = pv_dt0 + i;
                wmma::load_matrix_sync(bv, &sh.kv[ks * 16][dt * 16], 256);
                wmma::mma_sync(oacc[i], ap, bv, oacc[i]);
            }
        }
        __syncthreads();
    }
    // Store output fragments over the (no longer needed) shared buffers, then scale each head row by 1 / l.
    float* const obuf = reinterpret_cast<float*>(&sh);
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int dt = pv_dt0 + i;
        wmma::store_matrix_sync(obuf + (size_t) pv_tok * 16 * 256 + dt * 16, oacc[i], 256, wmma::mem_row_major);
    }
    __syncthreads();
    const int ntok = active1 ? 2 : 1;
    for (int idx = tid; idx < ntok * 16 * 256; idx += 256) {
        const int tok = idx / (16 * 256);
        const int rem = idx - tok * 16 * 256;
        const int h = rem >> 8, d = rem & 255;
        const float inv = sh.sl[tok][h] > 0.f ? 1.0f / sh.sl[tok][h] : 0.f;
        out[((size_t) (tok == 0 ? t0 : t1) * 16 + h) * 256 + d] = obuf[idx] * inv;
    }
}

// Tensor-core attention for one query token with a possible per-token key list (selected keys or causal): 8 warps,
// 32-key supertiles, QK split four ways over the K dimension (two key tiles of 16 keys x four 64-dim slices fill all
// warps), then softmax and P * V into two 16-dim output tiles a warp.  Shared memory fits two blocks a multiprocessor.
struct NemochonkAttnSelShared {
    __half q[16][256];            // 8192 B
    __half kv[32][256];           // 16384 B: K then V of the current 32-key tile
    float part[4][16][32];        // 8192 B: K-quarter partial scores [quarter][head][key]
    __half ph[16][32];            // 1024 B
    float sm[16];                 // 64 B
    float sl[16];                 // 64 B
};

__global__ void __launch_bounds__(256) nemochonk_attend_tf_sel_kernel(
    const float* __restrict__ q, const uint16_t* __restrict__ kc, const uint16_t* __restrict__ vc,
    const int32_t* __restrict__ sel, const int32_t* __restrict__ sel_n, int sel_stride, int64_t pos, int rows,
    float* __restrict__ out, float scale) {
    using namespace nvcuda;
    __shared__ NemochonkAttnSelShared sh;
    const int t = blockIdx.x;
    if (t >= rows) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const int ns = sel ? sel_n[t] : 0;
    const bool use_sel = sel && ns > 0;
    const int nkeys = use_sel ? ns : (int) (pos + t + 1);
    const int32_t* const srow = use_sel ? sel + (size_t) t * sel_stride : nullptr;
    auto key_at = [&](int j) { return srow ? srow[j] : j; };
    for (int i = tid; i < 16 * 256; i += 256) {
        const int h = i >> 8, d = i & 255;
        sh.q[h][d] = __float2half(q[((size_t) t * 16 + h) * 256 + d]);
    }
    if (tid < 16) {
        sh.sm[tid] = -INFINITY;
        sh.sl[tid] = 0.f;
    }
    __syncthreads();
    const int qk_kt = wid >> 2, qk_kq = wid & 3;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> aq;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> bk;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> sacc;
    auto load_tile = [&](const uint16_t* cache, int tile0) {
        const int maxkey = nkeys - 1;
        for (int e = tid; e < 4096; e += 256) {
            const int kk = e >> 7, d2 = (e & 127) * 2;
            const int j = tile0 + kk;
            const int key = key_at(j < nkeys ? j : maxkey);
            const uint16_t* src = cache + (size_t) key * 256 + d2;
            *reinterpret_cast<__half2*>(&sh.kv[kk][d2]) = *reinterpret_cast<const __half2*>(src);
        }
    };
    auto compute_qk = [&]() {
        wmma::fill_fragment(sacc, 0.f);
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int kdim = qk_kq * 64 + ks * 16;
            wmma::load_matrix_sync(aq, &sh.q[0][kdim], 256);
            wmma::load_matrix_sync(bk, &sh.kv[qk_kt * 16][kdim], 256);
            wmma::mma_sync(sacc, aq, bk, sacc);
        }
        wmma::store_matrix_sync(&sh.part[qk_kq][0][qk_kt * 16], sacc, 32, wmma::mem_row_major);
    };
    // Pass 1: per-head max.
    for (int tile0 = 0; tile0 < nkeys; tile0 += 32) {
        load_tile(kc, tile0);
        __syncthreads();
        compute_qk();
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int h = wid * 2 + i;
            const int j = tile0 + lane;
            float s = -INFINITY;
            if (j < nkeys) {
                s = sh.part[0][h][lane] + sh.part[1][h][lane] + sh.part[2][h][lane] + sh.part[3][h][lane];
                s *= scale;
            }
            const float tm = attn_warp_max(s);
            if (lane == 0 && tm > sh.sm[h]) sh.sm[h] = tm;
        }
        __syncthreads();
    }
    // Pass 2: P = exp(s - max), row sums and P * V.
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> oacc[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) wmma::fill_fragment(oacc[i], 0.f);
    const int dt0 = wid * 2;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> ap;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bv;
    for (int tile0 = 0; tile0 < nkeys; tile0 += 32) {
        load_tile(kc, tile0);
        __syncthreads();
        compute_qk();
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int h = wid * 2 + i;
            const int j = tile0 + lane;
            float p = 0.f;
            if (j < nkeys) {
                const float s = (sh.part[0][h][lane] + sh.part[1][h][lane] + sh.part[2][h][lane] +
                                 sh.part[3][h][lane]) * scale;
                p = expf(s - sh.sm[h]);
            }
            sh.ph[h][lane] = __float2half(p);
            const float ls = attn_warp_sum(p);
            if (lane == 0) sh.sl[h] += ls;
        }
        __syncthreads();
        load_tile(vc, tile0);
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            wmma::load_matrix_sync(ap, &sh.ph[0][ks * 16], 32);
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int dt = dt0 + i;
                wmma::load_matrix_sync(bv, &sh.kv[ks * 16][dt * 16], 256);
                wmma::mma_sync(oacc[i], ap, bv, oacc[i]);
            }
        }
        __syncthreads();
    }
    float* const obuf = reinterpret_cast<float*>(&sh);
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int dt = dt0 + i;
        wmma::store_matrix_sync(obuf + dt * 16, oacc[i], 256, wmma::mem_row_major);
    }
    __syncthreads();
    for (int idx = tid; idx < 16 * 256; idx += 256) {
        const int h = idx >> 8, d = idx & 255;
        const float inv = sh.sl[h] > 0.f ? 1.0f / sh.sl[h] : 0.f;
        out[((size_t) t * 16 + h) * 256 + d] = obuf[idx] * inv;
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
    // Two 16-lane groups a warp: group g covers heads g and 2+g with 8 dims a lane, so one xor-shuffle loop
    // reduces both groups' dots at once (9 shuffles a key instead of 20 for four separate warp reductions).
    const int grp = lane >> 4, sl = lane & 15;
    const int qh_sel[2] = {grp, grp + 2};
    float qreg[2][8], wreg[2];
#pragma unroll
    for (int gg = 0; gg < 2; ++gg) {
        const int h = qh_sel[gg];
        if (h < heads) {
            wreg[gg] = wr[h] * wscale;
            const float* const qh = qr + (size_t) h * (size_t) dim + sl * 8;
#pragma unroll
            for (int q = 0; q < 8; ++q) qreg[gg][q] = qh[q];
        } else {
            wreg[gg] = 0.f;
#pragma unroll
            for (int q = 0; q < 8; ++q) qreg[gg][q] = 0.f;
        }
    }
    for (int base = 0; base < nkeys; base += 8) {
        const int j = base + wid;
        if (j < nkeys) {
            const uint16_t* const krow = kc + (size_t) j * (size_t) dim + sl * 8;
            float kf[8];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float2 f = __half22float2(*reinterpret_cast<const __half2*>(krow + q * 2));
                kf[2 * q] = f.x;
                kf[2 * q + 1] = f.y;
            }
            float total = 0.f;
#pragma unroll
            for (int gg = 0; gg < 2; ++gg) {
                float d = 0.f;
#pragma unroll
                for (int q = 0; q < 8; ++q) d += qreg[gg][q] * kf[q];
#pragma unroll
                for (int o = 1; o < 16; o <<= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
                total += fmaxf(d, 0.f) * wreg[gg];
            }
            total += __shfl_xor_sync(0xffffffffu, total, 16);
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

// The second card's experts are rows [0, ec_rows) of the grouped order; it sums those rows per token on its own
// device and sends only the token-width partial sums back (2-3x fewer bytes over its slow PCIe link than the rows).
__global__ void ecard_sum_rows_kernel(float* __restrict__ partial, const float* __restrict__ down,
                                      const int32_t* __restrict__ tok_use, const float* __restrict__ tok_w, int used,
                                      int width, int ec_rows) {
    const int t = blockIdx.x;
    for (int col = threadIdx.x; col < width; col += blockDim.x) {
        float acc = 0.f;
        for (int k = 0; k < used; ++k) {
            const int u = tok_use[(size_t) t * used + k];
            if (u < ec_rows) acc += tok_w[(size_t) t * used + k] * down[(size_t) u * width + col];
        }
        partial[(size_t) t * width + col] = acc;
    }
}

void nemochonk_ecard_sum_rows(float* partial, const float* down, const int32_t* tok_use, const float* tok_w, int tokens,
                              int used, int width, int ec_rows, void* stream) {
    if (tokens <= 0 || used <= 0 || width <= 0) return;
    ecard_sum_rows_kernel<<<tokens, 256, 0, cs(stream)>>>(partial, down, tok_use, tok_w, used, width, ec_rows);
    ck("nemochonk_ecard_sum_rows");
}

__global__ void moe_sum_add_ecard_kernel(const float* __restrict__ down, const int32_t* __restrict__ tok_use,
                                         const float* __restrict__ tok_w, const float* __restrict__ partial,
                                         float* __restrict__ out, int used, int width, int ec_rows) {
    const int t = blockIdx.x;
    for (int col = threadIdx.x; col < width; col += blockDim.x) {
        float acc = 0.f;
        for (int k = 0; k < used; ++k) {
            const int u = tok_use[(size_t) t * used + k];
            if (u >= ec_rows) acc += tok_w[(size_t) t * used + k] * down[(size_t) u * width + col];
        }
        out[(size_t) t * width + col] += acc + partial[(size_t) t * width + col];
    }
}

void nemochonk_moe_sum_add_ecard(const float* down, const int32_t* tok_use, const float* tok_w, const float* partial,
                                 float* out, int tokens, int used, int width, int ec_rows, void* stream) {
    if (tokens <= 0 || used <= 0 || width <= 0) return;
    moe_sum_add_ecard_kernel<<<tokens, 256, 0, cs(stream)>>>(down, tok_use, tok_w, partial, out, used, width, ec_rows);
    ck("nemochonk_moe_sum_add_ecard");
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
               const float* ssm_norm, float* qn, float* kn, float* vn, float* beta_sig, float* decay,
               float* conv_state, float* rec_state, float* out, int rows, int heads, int updates, float rms_eps,
               bool has_decay_min, float decay_min, void* stream) {
    if (rows <= 0) return;
    if (updates != 3) throw std::invalid_argument("gdp_layer: exactly 3 householder updates are supported");
    cudaStream_t s = cs(stream);
    static const bool gdp_trace = [] {
        const char* v = std::getenv("STRATA_GDP_TRACE");
        return v && v[0] == '1';
    }();
    static cudaEvent_t tev[5] = {};
    if (gdp_trace && !tev[0])
        for (int i = 0; i < 5; ++i) cudaEventCreate(&tev[i]);
    static const bool gdp_v2 = [] {
        const char* v = std::getenv("STRATA_GDP_V2");
        return v && v[0] == '1';
    }();
    static const bool gdp_rec32 = [] {
        const char* v = std::getenv("STRATA_GDP_REC32");
        return v && v[0] == '1';
    }();
    static const bool gdp_rec_smem = [] {
        const char* v = std::getenv("STRATA_GDP_REC_SMEM");
        return !(v && v[0] == '0');
    }();
    const int q_width = heads * 128, k_width = updates * q_width, v_width = updates * heads * 64;
    const int total = q_width + k_width + v_width;
    if (gdp_trace) cudaEventRecord(tev[0], s);
    if (!gdp_v2) {
        gdp_prep_kernel<<<dim3(rows, heads), 256, 0, s>>>(q_proj, k_proj, v_proj, alpha, beta, conv_w, a, dt_b,
                                                          conv_state, qn, kn, vn, beta_sig, decay, rows, heads,
                                                          has_decay_min, decay_min);
    } else {
        gdp_head_params_kernel<<<grid(rows * heads, 256), 256, 0, s>>>(alpha, beta, a, dt_b, beta_sig, decay, rows,
                                                                       heads, has_decay_min, decay_min);
        gdp_conv_scan_kernel<64><<<dim3(grid(total, 256), grid(rows, 64)), 256, 0, s>>>(
            q_proj, k_proj, v_proj, conv_w, conv_state, qn, kn, vn, rows, q_width, k_width, v_width);
        gdp_qk_norm_kernel<<<grid(rows * ((q_width + k_width) / 128), 8), 256, 0, s>>>(qn, kn, rows, q_width, k_width);
    }
    ck("gdp_prep");
    if (gdp_trace) cudaEventRecord(tev[1], s);
    gdp_state_kernel<<<(total + 255) / 256, 256, 0, s>>>(q_proj, k_proj, v_proj, conv_state, rows, q_width, k_width,
                                                         v_width);
    ck("gdp_state");
    if (gdp_trace) cudaEventRecord(tev[2], s);
    if (gdp_rec_smem)
        gdp_rec_shared_kernel<<<heads * 4, 256, 0, s>>>(qn, kn, vn, beta_sig, decay, gate_proj, rec_state, out, rows,
                                                         heads);
    else if (gdp_rec32)
        gdp_rec_warp_kernel<<<heads * 8, 256, 0, s>>>(qn, kn, vn, beta_sig, decay, gate_proj, rec_state, out, rows,
                                                       heads);
    else
        gdp_rec_kernel<<<heads * 4, 256, 0, s>>>(qn, kn, vn, beta_sig, decay, gate_proj, rec_state, out, rows, heads);
    ck("gdp_rec");
    if (gdp_trace) cudaEventRecord(tev[3], s);
    gdp_norm_kernel<<<rows * heads, 64, 0, s>>>(out, ssm_norm, rows, heads, rms_eps);
    ck("gdp_norm");
    if (gdp_trace) {
        cudaEventRecord(tev[4], s);
        cudaEventSynchronize(tev[4]);
        float t[4] = {};
        for (int i = 0; i < 4; ++i) cudaEventElapsedTime(&t[i], tev[i], tev[i + 1]);
        std::fprintf(stderr, "GDPTRACE n=%d prep=%.3f state=%.3f rec=%.3f norm=%.3f\n", rows, t[0], t[1], t[2], t[3]);
    }
}

void nemochonk_attend(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, const int32_t* sel,
                      const int32_t* sel_n, int sel_stride, int64_t pos, int rows, float* out, int dim, int n_head,
                      float scale, void* stream, float* split_scratch, size_t split_floats, bool sel_active) {
    if (rows <= 0) return;
    if (dim % 32 != 0 || dim > 256 || n_head % 2 != 0 || n_head > 16)
        throw std::invalid_argument("nemochonk_attend: dim must be a multiple of 32 up to 256 and heads even up to 16");
    static const bool tf_on = [] {
        const char* v = std::getenv("STRATA_ATTN_TF");
        return !(v && v[0] == '0');
    }();
    if (tf_on && rows > 8 && dim == 256 && n_head == 16) {
        if (!sel_active) {
            nemochonk_attend_tf_kernel<<<(rows + 1) / 2, 256, 0, cs(stream)>>>(q, k_cache, v_cache, rows, pos, out,
                                                                               scale);
            ck("nemochonk_attend_tf");
        } else {
            nemochonk_attend_tf_sel_kernel<<<rows, 256, 0, cs(stream)>>>(q, k_cache, v_cache, sel, sel_n, sel_stride,
                                                                         pos, rows, out, scale);
            ck("nemochonk_attend_tf_sel");
        }
        return;
    }
    const int64_t ctx = pos + rows;
    int splits = 1;
    static const bool split_on = [] {
        const char* v = std::getenv("STRATA_ATTN_SPLIT");
        return !(v && v[0] == '0');
    }();
    if (split_scratch && split_on && rows <= 8 && ctx >= 128) {
        int maxs = 64 / rows;
        if (maxs > 32) maxs = 32;
        int want = (int) (ctx / 64);
        if (want > maxs) want = maxs;
        if (want < 2) want = 2;
        if (split_floats >= (size_t) rows * (size_t) want * 16u * 258u) splits = want;
    }
    switch (dim / 32) {
#define NEMO_ATTN_CASE(N)                                                                                       \
    case N:                                                                                                     \
        if (splits > 1) {                                                                                       \
            nemochonk_attend_split_kernel<N><<<dim3(rows, splits), 256, 0, cs(stream)>>>(                      \
                q, k_cache, v_cache, sel, sel_n, sel_stride, pos, rows, dim, n_head, scale, splits,             \
                split_scratch);                                                                                 \
            nemochonk_attend_merge_kernel<N><<<rows, 256, 0, cs(stream)>>>(split_scratch, splits, out, rows,    \
                                                                           dim, n_head);                        \
        } else {                                                                                                \
            nemochonk_attend_kernel<N><<<rows, 256, 0, cs(stream)>>>(q, k_cache, v_cache, sel, sel_n,           \
                                                                      sel_stride, pos, rows, out, dim, n_head, \
                                                                      scale);                                   \
        }                                                                                                       \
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

__global__ void copy_host_to_dev_kernel(float* __restrict__ d, const float* __restrict__ h, int64_t n) {
    const int64_t n4 = n >> 2;
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    float4* __restrict__ d4 = reinterpret_cast<float4*>(d);
    const float4* __restrict__ h4 = reinterpret_cast<const float4*>(h);
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) d4[i] = h4[i];
    if ((n & 3) && blockIdx.x == 0 && threadIdx.x < (int) (n & 3)) {
        const int64_t j = (n4 << 2) + threadIdx.x;
        d[j] = h[j];
    }
}

void nemochonk_copy_host_to_dev(float* dst_dev, const float* src_mapped, int64_t floats, void* stream) {
    if (floats < 0) throw std::invalid_argument("nemochonk_copy_host_to_dev: negative size");
    if (floats == 0) return;
    copy_host_to_dev_kernel<<<64, 256, 0, cs(stream)>>>(dst_dev, src_mapped, floats);
    ck("nemochonk_copy_host_to_dev");
}

__global__ void copy_dev_to_host_kernel(int32_t* __restrict__ d, const int32_t* __restrict__ s, int64_t n,
                                        int tail, const int8_t* __restrict__ sb, int8_t* __restrict__ db) {
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    const int64_t n4 = n >> 2;
    int4* __restrict__ d4 = reinterpret_cast<int4*>(d);
    const int4* __restrict__ s4 = reinterpret_cast<const int4*>(s);
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) d4[i] = s4[i];
    for (int i = threadIdx.x; i < (int) (n & 3) && blockIdx.x == 0; i += blockDim.x) {
        const int64_t k = (n4 << 2) + i;
        reinterpret_cast<int32_t*>(d)[k] = reinterpret_cast<const int32_t*>(s)[k];
    }
    if (tail && blockIdx.x == 0 && threadIdx.x < tail) {
        const int64_t off = n * 4 + threadIdx.x;
        db[off] = sb[off];
    }
    __threadfence_system();
}

void nemochonk_copy_dev_to_host(int32_t* dst_mapped, const int32_t* src_dev, int64_t ints, void* stream) {
    if (ints < 0) throw std::invalid_argument("nemochonk_copy_dev_to_host: negative size");
    if (ints == 0) return;
    copy_dev_to_host_kernel<<<64, 256, 0, cs(stream)>>>(dst_mapped, src_dev, ints, 0,
                                                        reinterpret_cast<const int8_t*>(src_dev),
                                                        reinterpret_cast<int8_t*>(dst_mapped));
    ck("nemochonk_copy_dev_to_host");
}

__global__ void copy_router_kernel(float* __restrict__ hrl, const float* __restrict__ rl, float* __restrict__ hx,
                                   const float* __restrict__ xn, int rl_n, int x_n) {
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < rl_n; i += stride) hrl[i] = rl[i];
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < x_n; i += stride) hx[i] = xn[i];
}

void nemochonk_copy_router(float* h_rl_dev, const float* rl, float* h_x_dev, const float* xn, int rl_count, int x_count,
                           void* stream) {
    if (rl_count < 0 || x_count < 0) throw std::invalid_argument("nemochonk_copy_router: negative size");
    if (rl_count == 0 && x_count == 0) return;
    copy_router_kernel<<<64, 256, 0, cs(stream)>>>(h_rl_dev, rl, h_x_dev, xn, rl_count, x_count);
    ck("nemochonk_copy_router");
}

__global__ void copy_meta_kernel(int32_t* __restrict__ db, int32_t* __restrict__ df, int32_t* __restrict__ du,
                                 float* __restrict__ dw, const int32_t* __restrict__ hb, const int32_t* __restrict__ hf,
                                 const int32_t* __restrict__ hu, const float* __restrict__ hw, int nb, int rr) {
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < nb; i += stride) db[i] = hb[i];
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < rr; i += stride) {
        df[i] = hf[i];
        du[i] = hu[i];
        dw[i] = hw[i];
    }
}

void nemochonk_copy_meta(int32_t* d_bounds, int32_t* d_from, int32_t* d_tok_use, float* d_tok_w,
                         const int32_t* h_bounds, const int32_t* h_from, const int32_t* h_tok_use,
                         const float* h_tok_w, int n_bounds, int rr, void* stream) {
    if (rr < 0 || n_bounds < 0) throw std::invalid_argument("nemochonk_copy_meta: negative size");
    if (rr == 0 && n_bounds == 0) return;
    copy_meta_kernel<<<64, 256, 0, cs(stream)>>>(d_bounds, d_from, d_tok_use, d_tok_w, h_bounds, h_from, h_tok_use,
                                                 h_tok_w, n_bounds, rr);
    ck("nemochonk_copy_meta");
}

__global__ void set_i32_pair_kernel(int32_t* dst, int32_t a, int32_t b) {
    dst[0] = a;
    dst[1] = b;
}

void nemochonk_set_i32_pair(int32_t* dst, int32_t a, int32_t b, void* stream) {
    if (!dst) throw std::invalid_argument("nemochonk_set_i32_pair: null dst");
    set_i32_pair_kernel<<<1, 1, 0, cs(stream)>>>(dst, a, b);
    ck("nemochonk_set_i32_pair");
}

}  // namespace strata::poly

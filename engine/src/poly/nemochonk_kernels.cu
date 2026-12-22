// src/poly/nemochonk_kernels.cu - NemoChonk's kernels: static hyper-connections, relu^2 clamped rows, the gated
// delta-product (GDP) recurrence, causal DSA attention and the lightning indexer selection.
#include "strata/poly/nemochonk_kernels.hpp"

#include "strata/poly/kernels.hpp"

#include <cuda_fp16.h>
#include <atomic>
#include <cuda_runtime.h>
#include <algorithm>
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
                                      const float* __restrict__ norm, float* __restrict__ out, int n_embd, int rows,
                                      int hc, float eps) {
    extern __shared__ float tmp[];
    __shared__ float part[8];
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const float* const rp = r + (size_t) row * (size_t) hc * (size_t) n_embd;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        float s = 0.f;
        for (int h = 0; h < hc; ++h) s += w[h] * rp[(size_t) h * n_embd + i];
        tmp[i] = s;
    }
    float ss = 0.f;
    for (int i = tid; i < n_embd; i += blockDim.x) ss += tmp[i] * tmp[i];
    ss = block_sum(ss, part);
    const float scale = 1.0f / sqrtf(ss / float(n_embd) + eps);
    float* const op = out + (size_t) row * (size_t) n_embd;
    for (int i = tid; i < n_embd; i += blockDim.x) op[i] = tmp[i] * scale * norm[i];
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

__global__ void hc_static_write_v4_kernel(const float* __restrict__ update, const float* __restrict__ write_w,
                                          const float* __restrict__ mix, float* __restrict__ r, int n_embd, int rows,
                                          int hc) {
    const int n4 = n_embd >> 2;
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) << 2;
    const int row = blockIdx.y;
    if ((i >> 2) >= n4 || row >= rows) return;
    float* const rp = r + ((size_t) row * hc) * n_embd + i;
    float4 in[8];
    for (int s = 0; s < hc; ++s) in[s] = *reinterpret_cast<const float4*>(rp + (size_t) s * n_embd);
    const float4 u = *reinterpret_cast<const float4*>(update + (size_t) row * n_embd + i);
    for (int dst = 0; dst < hc; ++dst) {
        const float wd = write_w[dst];
        float4 v = make_float4(wd * u.x, wd * u.y, wd * u.z, wd * u.w);
        for (int src = 0; src < hc; ++src) {
            const float m = mix[src + hc * dst];
            const float4 a = in[src];
            v.x += m * a.x;
            v.y += m * a.y;
            v.z += m * a.z;
            v.w += m * a.w;
        }
        *reinterpret_cast<float4*>(rp + (size_t) dst * n_embd) = v;
    }
}

__global__ void hc_static_write2_v4_kernel(const float* __restrict__ update_a, const float* __restrict__ update_b,
                                           const float* __restrict__ write_w, const float* __restrict__ mix,
                                           float* __restrict__ r, int n_embd, int rows, int hc) {
    const int n4 = n_embd >> 2;
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) << 2;
    const int row = blockIdx.y;
    if ((i >> 2) >= n4 || row >= rows) return;
    float* const rp = r + ((size_t) row * hc) * n_embd + i;
    float4 in[8];
    for (int s = 0; s < hc; ++s) in[s] = *reinterpret_cast<const float4*>(rp + (size_t) s * n_embd);
    const float4 ua = *reinterpret_cast<const float4*>(update_a + (size_t) row * n_embd + i);
    const float4 ub = *reinterpret_cast<const float4*>(update_b + (size_t) row * n_embd + i);
    const float4 u = make_float4(ua.x + ub.x, ua.y + ub.y, ua.z + ub.z, ua.w + ub.w);
    for (int dst = 0; dst < hc; ++dst) {
        const float wd = write_w[dst];
        float4 v = make_float4(wd * u.x, wd * u.y, wd * u.z, wd * u.w);
        for (int src = 0; src < hc; ++src) {
            const float m = mix[src + hc * dst];
            const float4 a = in[src];
            v.x += m * a.x;
            v.y += m * a.y;
            v.z += m * a.z;
            v.w += m * a.w;
        }
        *reinterpret_cast<float4*>(rp + (size_t) dst * n_embd) = v;
    }
}

__global__ void hc_static_read2_kernel(const float* __restrict__ r, const float* __restrict__ wa,
                                       const float* __restrict__ wb, const float* __restrict__ na,
                                       const float* __restrict__ nb, float* __restrict__ oa, float* __restrict__ ob,
                                       int n_embd, int rows, int hc, float eps) {
    extern __shared__ float tmp[];
    float* const ta = tmp;
    float* const tb = tmp + n_embd;
    __shared__ float part[8][2];
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const float* const rp = r + (size_t) row * (size_t) hc * (size_t) n_embd;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        float a = 0.f, b = 0.f;
        for (int h = 0; h < hc; ++h) {
            const float v = rp[(size_t) h * n_embd + i];
            a += wa[h] * v;
            b += wb[h] * v;
        }
        ta[i] = a;
        tb[i] = b;
    }
    float ssa = 0.f, ssb = 0.f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        ssa += ta[i] * ta[i];
        ssb += tb[i] * tb[i];
    }
    ssa = warp_sum(ssa);
    ssb = warp_sum(ssb);
    if ((tid & 31) == 0) {
        part[tid >> 5][0] = ssa;
        part[tid >> 5][1] = ssb;
    }
    __syncthreads();
    float sa = 0.f, sb = 0.f;
    for (int k = 0; k < int(blockDim.x) / 32; ++k) {
        sa += part[k][0];
        sb += part[k][1];
    }
    const float scaleA = 1.0f / sqrtf(sa / float(n_embd) + eps);
    const float scaleB = 1.0f / sqrtf(sb / float(n_embd) + eps);
    float* const oap = oa + (size_t) row * (size_t) n_embd;
    float* const obp = ob + (size_t) row * (size_t) n_embd;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        oap[i] = ta[i] * scaleA * na[i];
        obp[i] = tb[i] * scaleB * nb[i];
    }
}

__global__ void hc_static_write_read_kernel(const float* __restrict__ update, const float* __restrict__ write_w,
                                            const float* __restrict__ mix, float* __restrict__ r,
                                            const float* __restrict__ wRead, const float* __restrict__ norm,
                                            float* __restrict__ out, int n_embd, int rows, int hc, float eps) {
    extern __shared__ float tmp[];
    __shared__ float part[8];
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const float* const up = update + (size_t) row * (size_t) n_embd;
    float* const rp = r + (size_t) row * (size_t) hc * (size_t) n_embd;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        float in[8];
        for (int s = 0; s < hc; ++s) in[s] = rp[(size_t) s * n_embd + i];
        const float u = up[i];
        float y = 0.f;
        for (int dst = 0; dst < hc; ++dst) {
            float v = write_w[dst] * u;
            for (int src = 0; src < hc; ++src) v += mix[src + hc * dst] * in[src];
            rp[(size_t) dst * n_embd + i] = v;
            y += wRead[dst] * v;
        }
        tmp[i] = y;
    }
    float ss = 0.f;
    for (int i = tid; i < n_embd; i += blockDim.x) ss += tmp[i] * tmp[i];
    ss = block_sum(ss, part);
    const float scale = 1.0f / sqrtf(ss / float(n_embd) + eps);
    float* const op = out + (size_t) row * (size_t) n_embd;
    for (int i = tid; i < n_embd; i += blockDim.x) op[i] = tmp[i] * scale * norm[i];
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

// Warp-specialized row loader with a transposed shared layout (each 128-vector stored as
// [part 0..15][j 0..7] with a 12-float / 48-byte 16B-aligned stride): warps 0-3 load q and the three k updates as
// float4, warps 4-6 load v/gate/beta/decay; every compute thread reads two float4 per vector instead of eight
// scalar LDS.  Two shared buffers, one __syncthreads per row, next-row loads issued before the current row's
// serial update chain.
__global__ void __launch_bounds__(128) gdp_rec_shared_kernel(const float* __restrict__ qn, const float* __restrict__ kn,
                                                   const float* __restrict__ vn,
                                                   const float* __restrict__ beta_sig,
                                                   const float* __restrict__ decay_in,
                                                   const float* __restrict__ gate_proj,
                                                   float* __restrict__ rec_state, float* __restrict__ out,
                                                   int rows, int heads) {
    (void) gate_proj;
    constexpr int D = 128, V = 64, UPD = 3, CB = 8, VSTRIDE = 12;
    constexpr int QOFF = 0, KOFF = 16 * VSTRIDE, VOFF = KOFF + 3 * 16 * VSTRIDE, BOFF = VOFF + CB * 4,
                  ROWF = (BOFF + 4 + 3) & ~3;
    __shared__ __align__(16) float sbuf[2][ROWF];
    const int head = blockIdx.x >> 3, cblk = blockIdx.x & 7;
    if (head >= heads) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int col_local = tid >> 4, part = tid & 15;
    const int col = cblk * CB + col_local;
    const int q_width = heads * D, k_width = UPD * q_width, v_width = UPD * heads * V,
              gate_width = heads * V;
    const float scale = 1.0f / sqrtf((float) D);
    float st[8];
#pragma unroll
    for (int j = 0; j < 8; ++j)
        st[j] = rec_state[(size_t) head * V * D + (size_t) col * D + j * 16 + part];
    auto compute_row_at = [&](const float* sb, int row) {
        const float4 bd = *reinterpret_cast<const float4*>(sb + BOFF);
        const float dec = bd.x;
        const float4 vv = *reinterpret_cast<const float4*>(sb + VOFF + col_local * 4);
        const float vs[3] = {vv.x, vv.y, vv.z};
#pragma unroll
        for (int u = 0; u < UPD; ++u) {
            const float* kp = sb + KOFF + u * 16 * VSTRIDE + part * VSTRIDE;
            const float4 k0 = *reinterpret_cast<const float4*>(kp);
            const float4 k1 = *reinterpret_cast<const float4*>(kp + 4);
            const float kk[8] = {k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w};
            const float d0 = st[0]*kk[0] + st[1]*kk[1] + st[2]*kk[2] + st[3]*kk[3];
            const float d1 = st[4]*kk[4] + st[5]*kk[5] + st[6]*kk[6] + st[7]*kk[7];
            const float kv = group16_sum(d0 + d1);
            const float decay = u == 0 ? dec : 1.0f;
            const float bsu = u == 0 ? bd.y : (u == 1 ? bd.z : bd.w);
            const float delta = (vs[u] - decay * kv) * bsu;
#pragma unroll
            for (int j = 0; j < 8; ++j) st[j] = decay * st[j] + kk[j] * delta;
        }
        const float* qp = sb + QOFF + part * VSTRIDE;
        const float4 q0 = *reinterpret_cast<const float4*>(qp);
        const float4 q1 = *reinterpret_cast<const float4*>(qp + 4);
        const float e0 = st[0]*q0.x + st[1]*q0.y + st[2]*q0.z + st[3]*q0.w;
        const float e1 = st[4]*q1.x + st[5]*q1.y + st[6]*q1.z + st[7]*q1.w;
        const float dotq = group16_sum(e0 + e1);
        if (part == 0) out[(size_t) row * gate_width + head * V + col] = dotq * scale;
    };
    struct LReg { float4 a, b, vt, bd; };
    auto issue = [&](int row, LReg& lr) {
        if (row >= rows) return;
        if (warp == 0) {
            lr.a = reinterpret_cast<const float4*>(qn + (size_t) row * q_width + head * 128)[lane];
            lr.b = reinterpret_cast<const float4*>(kn + (size_t) row * k_width + head * 128)[lane];
            if (lane < CB) {
                const int cc = cblk * CB + lane;
                const float* vr = vn + (size_t) row * v_width + head * V + cc;
                lr.vt.x = vr[0];
                lr.vt.y = vr[(size_t) heads * V];
                lr.vt.z = vr[(size_t) 2 * heads * V];
                lr.vt.w = 0.f;
            } else if (lane == CB) {
                const float* bp2 = beta_sig + ((size_t) row * heads + head) * 3;
                lr.bd.x = decay_in[(size_t) row * heads + head];
                lr.bd.y = bp2[0];
                lr.bd.z = bp2[1];
                lr.bd.w = bp2[2];
            }
        } else if (warp == 1) {
            lr.a = reinterpret_cast<const float4*>(kn + (size_t) row * k_width + (size_t) 1 * q_width + head * 128)[lane];
            lr.b = reinterpret_cast<const float4*>(kn + (size_t) row * k_width + (size_t) 2 * q_width + head * 128)[lane];
        }
    };
    auto store_trans = [&](float* dst, const float4& v) {
        const float vals[4] = {v.x, v.y, v.z, v.w};
        const int d0 = lane * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = d0 + i;
            dst[(d & 15) * VSTRIDE + (d >> 4)] = vals[i];
        }
    };
    auto store = [&](int slot, const LReg& lr) {
        float* sb = &sbuf[slot][0];
        if (warp == 0) {
            store_trans(sb + QOFF, lr.a);
            store_trans(sb + KOFF, lr.b);
            if (lane < CB) *reinterpret_cast<float4*>(sb + VOFF + lane * 4) = lr.vt;
            else if (lane == CB) *reinterpret_cast<float4*>(sb + BOFF) = lr.bd;
        } else if (warp == 1) {
            store_trans(sb + KOFF + 16 * VSTRIDE, lr.a);
            store_trans(sb + KOFF + 32 * VSTRIDE, lr.b);
        }
    };
    LReg a0{}, a1{}, b0{}, b1{};
    issue(0, a0);
    store(0, a0);
    __syncthreads();
    if (rows > 1) issue(1, a0);
    for (int row = 0; row < rows; row += 2) {
        issue(row + 2, b0);
        compute_row_at(sbuf[0], row);
        if (row + 1 < rows) store(1, a0);
        __syncthreads();
        if (row + 1 >= rows) break;
        issue(row + 3, a0);
        compute_row_at(sbuf[1], row + 1);
        if (row + 2 < rows) store(0, b0);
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

// Fused conv4+SiLU+L2-norm prep for q/k and conv4+SiLU for v, one warp per 128-value vector and row chunk:
// each lane keeps its 4 channels' sliding window in registers and reads/writes one float4 per row, so every
// projection element is read once and every normalized output written once (the old per-(row, head) block read
// each projection row four times and wrote qn/kn/vn unnormalized before a separate pass).
__global__ void __launch_bounds__(256) gdp_prep_fused_kernel(
    const float* __restrict__ q_proj, const float* __restrict__ k_proj, const float* __restrict__ v_proj,
    const float* __restrict__ conv_w, const float* __restrict__ conv_state, float* __restrict__ qn,
    float* __restrict__ kn, float* __restrict__ vn, int rows, int heads, int chunk) {
    constexpr int D = 128, V = 64, UPD = 3;
    const int q_width = heads * D, k_width = UPD * q_width, v_width = UPD * heads * V;
    const int qk_vecs = (1 + UPD) * heads;
    const int v_vecs = (v_width + 127) / 128;
    const int total_vecs = qk_vecs + v_vecs;
    const int nchunks = (rows + chunk - 1) / chunk;
    const int task = (int) blockIdx.x * 8 + (int) (threadIdx.x >> 5);
    if (task >= total_vecs * nchunks) return;
    const int chunk_id = task / total_vecs;
    const int vec = task - chunk_id * total_vecs;
    const int r0 = chunk_id * chunk;
    if (r0 >= rows) return;
    const int lane = (int) (threadIdx.x & 31);
    const int n = rows - r0 < chunk ? rows - r0 : chunk;
    const bool is_q = vec < heads;
    const bool is_k = !is_q && vec < qk_vecs;
    const bool is_v = vec >= qk_vecs;
    int k_u = 0, head = 0, ch0 = 0, width = 0, conv_base = 0;
    const float* src = nullptr;
    float* dst = nullptr;
    int src_stride = 0, dst_stride = 0;
    if (is_q) {
        head = vec;
        ch0 = head * 128 + lane * 4;
        src = q_proj + ch0;
        dst = qn + ch0;
        src_stride = dst_stride = q_width;
        width = D;
        conv_base = ch0;
    } else if (is_k) {
        const int kv = vec - heads;
        k_u = kv / heads;
        head = kv - k_u * heads;
        ch0 = head * 128 + lane * 4;
        src = k_proj + (size_t) k_u * q_width + ch0;
        dst = kn + (size_t) k_u * q_width + ch0;
        src_stride = dst_stride = k_width;
        width = D;
        conv_base = q_width + k_u * q_width + ch0;
    } else {
        const int vv = vec - qk_vecs;
        ch0 = vv * 128 + lane * 4;
        src = v_proj + ch0;
        dst = vn + ch0;
        src_stride = dst_stride = v_width;
        width = v_width - vv * 128;
        conv_base = q_width + k_width + ch0;
    }
    const bool active = is_v ? (lane * 4 < width) : true;
    const int c0 = conv_base;  // first channel of this lane (multiple of 4)
    float4 wf[4];
    if (active) {
        const float4* wp = reinterpret_cast<const float4*>(conv_w + (size_t) c0 * 4);
#pragma unroll
        for (int j = 0; j < 4; ++j) wf[j] = wp[j];
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) wf[j] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    float4 p3 = make_float4(0.f, 0.f, 0.f, 0.f), p2 = p3, p1 = p3;
    if (active) {
        if (r0 == 0) {
            const float4* sp = reinterpret_cast<const float4*>(conv_state + (size_t) c0 * 3);
            const float4 s0 = sp[0], s1 = sp[1], s2 = sp[2];
            p3 = make_float4(s0.x, s0.w, s1.z, s2.y);
            p2 = make_float4(s0.y, s1.x, s1.w, s2.z);
            p1 = make_float4(s0.z, s1.y, s2.x, s2.w);
        } else {
            p3 = *reinterpret_cast<const float4*>(src + (size_t) (r0 - 3) * src_stride);
            p2 = *reinterpret_cast<const float4*>(src + (size_t) (r0 - 2) * src_stride);
            p1 = *reinterpret_cast<const float4*>(src + (size_t) (r0 - 1) * src_stride);
        }
    }
    auto act_silu = [](float v) { return v / (1.0f + expf(-v)); };
    for (int i = 0; i < n; ++i) {
        float4 out = make_float4(0.f, 0.f, 0.f, 0.f);
        if (active) {
            const float4 x = *reinterpret_cast<const float4*>(src + (size_t) (r0 + i) * src_stride);
            const float yx = act_silu(p3.x * wf[0].x + p2.x * wf[0].y + p1.x * wf[0].z + x.x * wf[0].w);
            const float yy = act_silu(p3.y * wf[1].x + p2.y * wf[1].y + p1.y * wf[1].z + x.y * wf[1].w);
            const float yz = act_silu(p3.z * wf[2].x + p2.z * wf[2].y + p1.z * wf[2].z + x.z * wf[2].w);
            const float yw = act_silu(p3.w * wf[3].x + p2.w * wf[3].y + p1.w * wf[3].z + x.w * wf[3].w);
            p3 = p2;
            p2 = p1;
            p1 = x;
            if (is_v) {
                out = make_float4(yx, yy, yz, yw);
            } else {
                // Same addition order as the old per-(row, head) block_sum: the four 32-channel warp
                // partials each reduce with xor masks (lane 4, 2, 1 for the four channels a lane holds), then
                // combine in warp order 0+1+2+3; keeps normalized q/k bit-exact with the old prep kernel.
                float s0 = yx * yx, s1 = yy * yy, s2 = yz * yz, s3 = yw * yw;
#pragma unroll
                for (int o : {4, 2, 1}) {
                    s0 += __shfl_xor_sync(0xffffffffu, s0, o);
                    s1 += __shfl_xor_sync(0xffffffffu, s1, o);
                    s2 += __shfl_xor_sync(0xffffffffu, s2, o);
                    s3 += __shfl_xor_sync(0xffffffffu, s3, o);
                }
                const float t0 = s0 + s2;
                const float t1 = s1 + s3;
                const float tot = t0 + t1;
                const float p0 = __shfl_sync(0xffffffffu, tot, 0);
                const float p1 = __shfl_sync(0xffffffffu, tot, 8);
                const float p2 = __shfl_sync(0xffffffffu, tot, 16);
                const float p3 = __shfl_sync(0xffffffffu, tot, 24);
                float ss = p0 + p1;
                ss += p2;
                ss += p3;
                const float inv = rsqrtf(ss + 1e-6f);
                out = make_float4(yx * inv, yy * inv, yz * inv, yw * inv);
            }
        }
        if (active) *reinterpret_cast<float4*>(dst + (size_t) (r0 + i) * dst_stride) = out;
    }
}

// Output RMS norm of one (row, head): 64 threads, the two warp sums in the original block_sum's order.
__global__ void gdp_norm_kernel(float* __restrict__ out, const float* __restrict__ gate_proj,
                                const float* __restrict__ ssm_norm, int rows, int heads, float rms_eps) {
    const int row_head = blockIdx.x;
    const int head = row_head % heads;
    const int row = row_head / heads;
    const int tid = threadIdx.x;
    const int gate_width = heads * 64;
    const size_t off = (size_t) row * gate_width + head * 64 + tid;
    float* const p = out + (size_t) row * gate_width + head * 64;
    __shared__ float part[2];
    const float gv = gate_proj[off];
    const float x = p[tid] * (gv / (1.0f + expf(-gv)));
    const float w = warp_sum(x * x);
    if ((tid & 31) == 0) part[tid >> 5] = w;
    __syncthreads();
    const float ss = part[0] + part[1];
    p[tid] = x * rsqrtf(ss / 64.0f + rms_eps) * ssm_norm[head * 64 + tid];
}

// ---------------------------------------------------------------- KV cache row formats (fp16, Q8_0, Q4_0)

// A quantized row is self-contained: codes followed by one fp16 scale per 32-value block (Q8_0), or packed
// block_q4_0 blocks (Q4_0).  These helpers read one row's value(s) on the fly so the kernels stay the same as
// the fp16 ones and need no extra dequantized buffer.

__device__ __forceinline__ float nemo_q8_clamp_scale(float amax) {
    if (!(amax > 0.0f)) return 0.0f;
    return fminf(amax / 127.0f, 515.5f);
}
__device__ __forceinline__ int8_t nemo_q8_code(float v, float id) {
    if (isnan(v)) return 0;
    float q = rintf(v * id);
    q = fminf(fmaxf(q, -127.0f), 127.0f);
    return (int8_t) q;
}
__device__ __forceinline__ float nemo_q8_scale(const uint8_t* row, int dim, int blk) {
    const uint16_t bits = *reinterpret_cast<const uint16_t*>(row + dim + (size_t) blk * 2);
    return __half2float(__ushort_as_half(bits));
}
__device__ __forceinline__ float nemo_q4_scale(const uint8_t* p) {
    const uint16_t bits = *reinterpret_cast<const uint16_t*>(p);
    return __half2float(__ushort_as_half(bits));
}

template <int FMT>
__device__ __forceinline__ float nemo_kv_value(const uint8_t* cache, size_t row_bytes, int key, int dim, int d) {
    const uint8_t* const row = cache + (size_t) key * row_bytes;
    if constexpr (FMT == 0) {
        return __half2float(*reinterpret_cast<const __half*>(row + (size_t) d * 2));
    } else if constexpr (FMT == 1) {
        const int blk = d >> 5;
        return (float) (int8_t) row[d] * nemo_q8_scale(row, dim, blk);
    } else {
        const int blk = d >> 5;
        const uint8_t* const p = row + (size_t) blk * 18;
        const uint8_t byte = p[2 + (d & 15)];
        const int code = (int) ((d & 16) ? (byte >> 4) : (byte & 0x0f)) - 8;
        return (float) code * nemo_q4_scale(p);
    }
}

template <int FMT>
__device__ __forceinline__ float2 nemo_kv_value2(const uint8_t* cache, size_t row_bytes, int key, int dim, int d2) {
    const uint8_t* const row = cache + (size_t) key * row_bytes;
    if constexpr (FMT == 0) {
        const __half2 h = *reinterpret_cast<const __half2*>(row + (size_t) d2 * 2);
        return __half22float2(h);
    } else if constexpr (FMT == 1) {
        const int blk = d2 >> 5;
        const float sc = nemo_q8_scale(row, dim, blk);
        return make_float2((float) (int8_t) row[d2] * sc, (float) (int8_t) row[d2 + 1] * sc);
    } else {
        const int blk = d2 >> 5;
        const uint8_t* const p = row + (size_t) blk * 18;
        const float sc = nemo_q4_scale(p);
        const int off = d2 & 31;
        int q0, q1;
        if (off < 16) {
            q0 = (int) (p[2 + off] & 0x0f) - 8;
            q1 = (int) (p[2 + off + 1] & 0x0f) - 8;
        } else {
            q0 = (int) (p[2 + off - 16] >> 4) - 8;
            q1 = (int) (p[2 + off - 15] >> 4) - 8;
        }
        return make_float2((float) q0 * sc, (float) q1 * sc);
    }
}

template <int FMT>
__device__ __forceinline__ void nemo_kv_values8(const uint8_t* cache, size_t row_bytes, int key, int dim, int off,
                                                float out[8]) {
    const uint8_t* const row = cache + (size_t) key * row_bytes;
    if constexpr (FMT == 0) {
        const __half* const krow = reinterpret_cast<const __half*>(row) + off;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float2 f = __half22float2(*reinterpret_cast<const __half2*>(krow + q * 2));
            out[2 * q] = f.x;
            out[2 * q + 1] = f.y;
        }
    } else if constexpr (FMT == 1) {
        const int blk = off >> 5;
        const float sc = nemo_q8_scale(row, dim, blk);
#pragma unroll
        for (int q = 0; q < 8; ++q) out[q] = (float) (int8_t) row[off + q] * sc;
    } else {
        const int blk = off >> 5;
        const uint8_t* const p = row + (size_t) blk * 18;
        const float sc = nemo_q4_scale(p);
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int d = off + q;
            const uint8_t byte = p[2 + (d & 15)];
            const int code = (int) ((d & 16) ? (byte >> 4) : (byte & 0x0f)) - 8;
            out[q] = (float) code * sc;
        }
    }
}

template <int FMT>
__device__ __forceinline__ void nemo_load_block_half(const uint8_t* cache, size_t row_bytes, int key, int dim, int blk,
                                                     __half* dst) {
    const uint8_t* const row = cache + (size_t) key * row_bytes;
    if constexpr (FMT == 0) {
        const __half* const src = reinterpret_cast<const __half*>(row) + (size_t) blk * 32;
#pragma unroll
        for (int j = 0; j < 32; ++j) dst[j] = src[j];
    } else if constexpr (FMT == 1) {
        const float sc = nemo_q8_scale(row, dim, blk);
        const int8_t* const c = reinterpret_cast<const int8_t*>(row + (size_t) blk * 32);
#pragma unroll
        for (int j = 0; j < 32; ++j) dst[j] = __float2half((float) c[j] * sc);
    } else {
        const uint8_t* const p = row + (size_t) blk * 18;
        const float sc = nemo_q4_scale(p);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint8_t byte = p[2 + j];
            dst[j] = __float2half((float) ((int) (byte & 0x0f) - 8) * sc);
            dst[j + 16] = __float2half((float) ((int) (byte >> 4) - 8) * sc);
        }
    }
}

template <int FMT>
__device__ __forceinline__ void nemo_load_tile_half(__half (*kv)[256], const uint8_t* cache, size_t row_bytes, int tile0,
                                                    int lim, int tid) {
    if constexpr (FMT == 0) {
        const int maxkey = lim - 1;
        for (int e = tid; e < 1024; e += 256) {
            const int kk = e >> 5;
            const int c = e & 31;
            const int key = tile0 + kk < lim ? tile0 + kk : maxkey;
            const uint4* src = reinterpret_cast<const uint4*>(cache + (size_t) key * row_bytes + (size_t) c * 16);
            reinterpret_cast<uint4*>(&kv[kk][0])[c] = *src;
        }
    } else {
        const int kk = tid >> 3;
        const int blk = tid & 7;
        const int key = tile0 + kk < lim ? tile0 + kk : lim - 1;
        nemo_load_block_half<FMT>(cache, row_bytes, key, 256, blk, kv[kk] + blk * 32);
    }
}

// ---------------------------------------------------------------- DSA attention

constexpr int kAttnTile = 16;

template <int NV, int FMT>
__global__ void nemochonk_attend_kernel(const float* __restrict__ q, const uint8_t* __restrict__ kc,
                                        const uint8_t* __restrict__ vc, size_t row_bytes,
                                        const int32_t* __restrict__ sel, const int32_t* __restrict__ sel_n,
                                        int sel_stride, int64_t pos, int rows, float* __restrict__ out, int dim,
                                        int n_head, float scale) {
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
            const float2 f = nemo_kv_value2<FMT>(kv ? vc : kc, row_bytes, key, dim, d2);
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
template <int NV, int FMT>
__global__ void nemochonk_attend_split_kernel(const float* __restrict__ q, const uint8_t* __restrict__ kc,
                                              const uint8_t* __restrict__ vc, size_t row_bytes,
                                              const int32_t* __restrict__ sel, const int32_t* __restrict__ sel_n,
                                              int sel_stride, int64_t pos, int rows, int dim, int n_head, float scale,
                                              int splits, float* __restrict__ scratch) {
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
            const float2 f = nemo_kv_value2<FMT>(kv ? vc : kc, row_bytes, key, dim, d2);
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

template <int FMT>
__global__ void __launch_bounds__(256) nemochonk_attend_tf_kernel(
    const float* __restrict__ q, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc, size_t row_bytes,
    int rows, int64_t pos, float* __restrict__ out, float scale) {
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
        nemo_load_tile_half<FMT>(sh.kv, kc, row_bytes, tile0, lim1, tid);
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
        nemo_load_tile_half<FMT>(sh.kv, kc, row_bytes, tile0, lim1, tid);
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
        nemo_load_tile_half<FMT>(sh.kv, vc, row_bytes, tile0, lim1, tid);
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

template <int FMT>
__global__ void __launch_bounds__(256) nemochonk_attend_tf_sel_kernel(
    const float* __restrict__ q, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc, size_t row_bytes,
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
    auto load_tile = [&](const uint8_t* cache, int tile0) {
        if constexpr (FMT == 0) {
            const int maxkey = nkeys - 1;
            for (int e = tid; e < 1024; e += 256) {
                const int kk = e >> 5, c = e & 31;
                const int j = tile0 + kk;
                const int key = key_at(j < nkeys ? j : maxkey);
                const uint4* src = reinterpret_cast<const uint4*>(cache + (size_t) key * row_bytes + (size_t) c * 16);
                reinterpret_cast<uint4*>(&sh.kv[kk][0])[c] = *src;
            }
        } else {
            const int kk = tid >> 3, blk = tid & 7;
            const int j = tile0 + kk;
            const int key = key_at(j < nkeys ? j : nkeys - 1);
            nemo_load_block_half<FMT>(cache, row_bytes, key, 256, blk, &sh.kv[kk][blk * 32]);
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

// ---------------------------------------------------------------- single-pass tensor-core sparse attention (sm80+)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void attn_mma16816(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t attn_pack_half2(__half lo, __half hi) {
    __half2 h2 = __halves2half2(lo, hi);
    return *reinterpret_cast<uint32_t*>(&h2);
}
#endif

struct NemochonkAttnOnlineShared {
    static constexpr int QLD = 264, KVLD = 264, PLD = 36, PHLD = 40;
    __half q[16][QLD];
    __half kv[32][KVLD];
    float part[2][16][PLD];
    __half ph[16][PHLD];
    float sm[16];
    float sl[16];
    float alpha[16];
};

// Single-pass online-softmax attention for one query token (16 query heads, one KV head, dim 256): K and V of a
// 32-key tile share one padded shared buffer (V is loaded while the softmax runs), QK runs as explicit m16n8k16
// products split over two K halves, and the P * V product accumulates into raw m16n8k16 fragments whose row layout
// is explicit so the running output can be rescaled by each head's alpha before the tile's product is added.
// Padded shared strides and the smaller partial buffer keep the block under 32 KB (3 blocks per SM).  Works for
// both selected-key rows and causal rows.
template <int FMT>
__global__ void __launch_bounds__(256) nemochonk_attend_online_kernel(
    const float* __restrict__ q, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc, size_t row_bytes,
    const int32_t* __restrict__ sel, const int32_t* __restrict__ sel_n, int sel_stride, int64_t pos, int rows,
    float* __restrict__ out, float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) unsigned char smem_raw[];
    NemochonkAttnOnlineShared& sh = *reinterpret_cast<NemochonkAttnOnlineShared*>(smem_raw);
    const int t = blockIdx.x;
    if (t >= rows) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, tig = lane & 3;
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
    const int qk_kh = wid >> 2, qk_nt = wid & 3;
    const int qkey = qk_nt * 8 + gid;
    float qacc[4] = {0.f, 0.f, 0.f, 0.f};
    auto compute_qk = [&]() {
        qacc[0] = qacc[1] = qacc[2] = qacc[3] = 0.f;
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const int kb = qk_kh * 128 + kk * 16;
            uint32_t a[4], b0, b1;
            a[0] = *reinterpret_cast<const uint32_t*>(&sh.q[gid][kb + 2 * tig]);
            a[1] = *reinterpret_cast<const uint32_t*>(&sh.q[gid + 8][kb + 2 * tig]);
            a[2] = *reinterpret_cast<const uint32_t*>(&sh.q[gid][kb + 8 + 2 * tig]);
            a[3] = *reinterpret_cast<const uint32_t*>(&sh.q[gid + 8][kb + 8 + 2 * tig]);
            b0 = *reinterpret_cast<const uint32_t*>(&sh.kv[qkey][kb + 2 * tig]);
            b1 = *reinterpret_cast<const uint32_t*>(&sh.kv[qkey][kb + 8 + 2 * tig]);
            attn_mma16816(qacc, a, b0, b1);
        }
        const int kc0 = qk_nt * 8 + 2 * tig;
        sh.part[qk_kh][gid][kc0] = qacc[0];
        sh.part[qk_kh][gid][kc0 + 1] = qacc[1];
        sh.part[qk_kh][gid + 8][kc0] = qacc[2];
        sh.part[qk_kh][gid + 8][kc0 + 1] = qacc[3];
    };
    const int dt0 = wid * 4;
    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.f;
    for (int tile0 = 0; tile0 < nkeys; tile0 += 32) {
        const int maxkey = nkeys - 1;
        if constexpr (FMT == 0) {
            for (int e = tid; e < 1024; e += 256) {
                const int kk = e >> 5, c = e & 31;
                const int j = tile0 + kk;
                const int key = key_at(j < nkeys ? j : maxkey);
                const uint4* sk = reinterpret_cast<const uint4*>(kc + (size_t) key * row_bytes + (size_t) c * 16);
                void* dk = &sh.kv[kk][0] + c * 8;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned)__cvta_generic_to_shared(dk)), "l"(sk) : "memory");
#else
                *reinterpret_cast<uint4*>(dk) = *sk;
#endif
            }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::: "memory");
#endif
        } else {
            const int kk = tid >> 3, blk = tid & 7;
            const int j = tile0 + kk;
            const int key = key_at(j < nkeys ? j : maxkey);
            nemo_load_block_half<FMT>(kc, row_bytes, key, 256, blk, &sh.kv[kk][blk * 32]);
        }
        __syncthreads();
        compute_qk();
        __syncthreads();
        if constexpr (FMT == 0) {
            for (int e = tid; e < 1024; e += 256) {
                const int kk = e >> 5, c = e & 31;
                const int j = tile0 + kk;
                const int key = key_at(j < nkeys ? j : maxkey);
                const uint4* sv = reinterpret_cast<const uint4*>(vc + (size_t) key * row_bytes + (size_t) c * 16);
                void* dv = &sh.kv[kk][0] + c * 8;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned)__cvta_generic_to_shared(dv)), "l"(sv) : "memory");
#else
                *reinterpret_cast<uint4*>(dv) = *sv;
#endif
            }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
        } else {
            const int kk = tid >> 3, blk = tid & 7;
            const int j = tile0 + kk;
            const int key = key_at(j < nkeys ? j : maxkey);
            nemo_load_block_half<FMT>(vc, row_bytes, key, 256, blk, &sh.kv[kk][blk * 32]);
        }
        const int tkeys = nkeys - tile0 < 32 ? nkeys - tile0 : 32;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int h = wid * 2 + i;
            float s = -INFINITY;
            if (lane < tkeys) {
                s = (sh.part[0][h][lane] + sh.part[1][h][lane]) * scale;
            }
            const float tm = attn_warp_max(s);
            const float m_old = sh.sm[h];
            const float mn = fmaxf(m_old, tm);
            const float alpha = (m_old == -INFINITY) ? 0.f : expf(m_old - mn);
            const float p = (lane < tkeys) ? expf(s - mn) : 0.f;
            sh.ph[h][lane] = __float2half(p);
            const float ps = attn_warp_sum(p);
            if (lane == 0) {
                sh.sm[h] = mn;
                sh.alpha[h] = alpha;
                sh.sl[h] = sh.sl[h] * alpha + ps;
            }
        }
        if constexpr (FMT == 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
        }
        __syncthreads();
        const float a0 = sh.alpha[gid], a1 = sh.alpha[gid + 8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc[i][0] *= a0;
            acc[i][1] *= a0;
            acc[i][2] *= a1;
            acc[i][3] *= a1;
        }
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k0 = ks * 16;
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(&sh.ph[gid][k0 + 2 * tig]);
            a[1] = *reinterpret_cast<const uint32_t*>(&sh.ph[gid + 8][k0 + 2 * tig]);
            a[2] = *reinterpret_cast<const uint32_t*>(&sh.ph[gid][k0 + 8 + 2 * tig]);
            a[3] = *reinterpret_cast<const uint32_t*>(&sh.ph[gid + 8][k0 + 8 + 2 * tig]);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int dt = dt0 + i;
                const int dim = dt * 8 + gid;
                const uint32_t b0 = attn_pack_half2(sh.kv[k0 + 2 * tig][dim], sh.kv[k0 + 2 * tig + 1][dim]);
                const uint32_t b1 =
                    attn_pack_half2(sh.kv[k0 + 2 * tig + 8][dim], sh.kv[k0 + 2 * tig + 9][dim]);
                attn_mma16816(acc[i], a, b0, b1);
            }
        }
        __syncthreads();
    }
    const float inv0 = sh.sl[gid] > 0.f ? 1.0f / sh.sl[gid] : 0.f;
    const float inv1 = sh.sl[gid + 8] > 0.f ? 1.0f / sh.sl[gid + 8] : 0.f;
    float* const o0 = out + ((size_t) t * 16 + gid) * 256;
    float* const o1 = out + ((size_t) t * 16 + gid + 8) * 256;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int dim = (dt0 + i) * 8 + 2 * tig;
        o0[dim] = acc[i][0] * inv0;
        o0[dim + 1] = acc[i][1] * inv0;
        o1[dim] = acc[i][2] * inv1;
        o1[dim + 1] = acc[i][3] * inv1;
    }
#endif
}

// ---------------------------------------------------------------- indexer top-k selection

__device__ __forceinline__ uint32_t ordered_key(float f) {
    const uint32_t b = __float_as_uint(f);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// One block (256 threads) a query row.  score_buf holds at least pos_row+1 floats.
template <int FMT>
__global__ void idx_select_row_kernel(const float* __restrict__ q_row, const float* __restrict__ w_row,
                                      const uint8_t* __restrict__ kc, size_t row_bytes, float* __restrict__ score_buf,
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
        float dots[4] = {0.f, 0.f, 0.f, 0.f};
        for (int d = 0; d < dim; ++d) {
            const float kv = nemo_kv_value<FMT>(kc, row_bytes, j, dim, d);
#pragma unroll
            for (int h = 0; h < 4; ++h)
                if (h < heads) dots[h] += sq[h * dim + d] * kv;
        }
        float score = 0.f;
        for (int h = 0; h < heads; ++h) score += fmaxf(dots[h], 0.f) * sw[h];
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

template <int FMT>
__global__ void idx_select_rows_kernel(const float* __restrict__ q_rows, const float* __restrict__ w_rows,
                                       const uint8_t* __restrict__ kc, size_t row_bytes, float* __restrict__ scores,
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
    auto score_key = [&](int j) {
        float kf[8];
        nemo_kv_values8<FMT>(kc, row_bytes, j, dim, sl * 8, kf);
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
    };
    int base = 0;
    for (; base + 16 <= nkeys; base += 16) {
        const int j1 = base + wid, j2 = base + 8 + wid;
        score_key(j1);
        score_key(j2);
    }
    for (; base + 8 <= nkeys; base += 8) score_key(base + wid);
    if (base + wid < nkeys) score_key(base + wid);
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

// Decode's indexer selection over a long context: the one query row's scores over its keys are computed by many
// blocks (one warp a key, the same reductions as idx_select_rows_kernel, so the scores agree to the bit), then one
// block picks top_k from them.  The single-block kernel spends its time on one SM while a decode call is one row.
template <int FMT>
__global__ void idx_score_dec_kernel(const float* __restrict__ q_rows, const float* __restrict__ w_rows,
                                     const uint8_t* __restrict__ kc, size_t row_bytes, float* __restrict__ scores,
                                     int rows, int64_t base_pos, int dim, int heads, float wscale, int score_stride) {
    const int r = blockIdx.y;
    if (r >= rows) return;
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gw = (int) blockIdx.x * (int) (blockDim.x >> 5) + wid;
    const int nw = (int) gridDim.x * (int) (blockDim.x >> 5);
    const int64_t p = base_pos + r;
    const int nkeys = (int) (p + 1);
    float* const sc = scores + (size_t) r * (size_t) score_stride;
    const float* const qr = q_rows + (size_t) r * (size_t) heads * (size_t) dim;
    const float* const wr = w_rows + (size_t) r * (size_t) heads;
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
    for (int j = gw; j < nkeys; j += nw) {
        float kf[8];
        nemo_kv_values8<FMT>(kc, row_bytes, j, dim, sl * 8, kf);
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

__global__ void idx_topk_row_kernel(const float* __restrict__ sc, int32_t* __restrict__ sel_row,
                                    int32_t* __restrict__ n_out, int nkeys, int top_k) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    __shared__ uint32_t hist[256];
    __shared__ int warp_sums[8];
    __shared__ int s_bin;
    const int top = top_k < nkeys ? top_k : nkeys;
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
    if (tid == 0) *n_out = top;
}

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

// The same sum for one range [rowbase, rowbase + nrows) of the rows the layer's tokens use (a streamed expert group):
// tok_use holds the row's global index, -1 for slots of the other card's experts.
__global__ void moe_sum_add_range_kernel(const float* __restrict__ down, const int32_t* __restrict__ tok_use,
                                         const float* __restrict__ tok_w, float* __restrict__ out, int used, int width,
                                         int rowbase, int nrows) {
    const int t = blockIdx.x;
    for (int col = threadIdx.x; col < width; col += blockDim.x) {
        float acc = 0.f;
        for (int k = 0; k < used; ++k) {
            const int u = tok_use[(size_t) t * used + k];
            if (u >= rowbase && u < rowbase + nrows)
                acc += tok_w[(size_t) t * used + k] * down[(size_t) (u - rowbase) * width + col];
        }
        out[(size_t) t * width + col] += acc;
    }
}

void nemochonk_moe_sum_add_range(const float* down, const int32_t* tok_use, const float* tok_w, float* out, int tokens,
                                 int used, int width, int rowbase, int nrows, void* stream) {
    if (tokens <= 0 || used <= 0 || width <= 0 || nrows <= 0) return;
    moe_sum_add_range_kernel<<<tokens, 256, 0, cs(stream)>>>(down, tok_use, tok_w, out, used, width, rowbase, nrows);
    ck("nemochonk_moe_sum_add_range");
}

// Dequantises Q8_0 token embeddings from mapped pinned host rows and writes all residual streams directly into
// device residual rows (replaces the CPU dequantise + 3-stream host copy + 180 MB H2D copy of a long prompt).
__global__ void __launch_bounds__(256) embed_q8_rows_kernel(const uint8_t* __restrict__ rows, float* __restrict__ out,
                                                            int rows_n, int n_embd, int streams, float scale) {
    const int t = blockIdx.x;
    if (t >= rows_n) return;
    const int nb = n_embd >> 5;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint8_t* const row = rows + (size_t) t * (size_t) nb * 34;
    for (int b = warp; b < nb; b += 8) {
        const uint8_t* const blk = row + (size_t) b * 34;
        const float d = __half2float(*reinterpret_cast<const __half*>(blk));
        const int q = (int) (int8_t) blk[2 + lane];
        float v = d * (float) q;
        v *= scale;
        const size_t base = (size_t) b * 32 + (size_t) lane;
        for (int s = 0; s < streams; ++s) out[((size_t) t * (size_t) streams + (size_t) s) * (size_t) n_embd + base] = v;
    }
}

void nemochonk_embed_q8_rows(const uint8_t* rows_mapped_host, float* out, int rows, int n_embd, int streams,
                             float scale, void* stream) {
    if (rows <= 0 || n_embd <= 0 || streams <= 0) return;
    embed_q8_rows_kernel<<<rows, 256, 0, cs(stream)>>>(rows_mapped_host, out, rows, n_embd, streams, scale);
    ck("nemochonk_embed_q8_rows");
}

// Adds a partial sum that another card wrote into mapped pinned host memory (zero-copy read: no copy engine work).
__global__ void moe_add_mapped_kernel(float* __restrict__ dst, const float* __restrict__ src, int64_t n) {
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) dst[i] += src[i];
}

__global__ void moe_add_mapped4_kernel(float* __restrict__ dst, const float* __restrict__ src, int64_t n4) {
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    float4* const d = reinterpret_cast<float4*>(dst);
    const float4* const s = reinterpret_cast<const float4*>(src);
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
        float4 a = d[i];
        const float4 b = s[i];
        a.x += b.x;
        a.y += b.y;
        a.z += b.z;
        a.w += b.w;
        d[i] = a;
    }
}

void nemochonk_moe_add_mapped(float* dst, const float* src_mapped_host, int64_t n, void* stream) {
    if (n <= 0) return;
    if ((n & 3) == 0 && ((uintptr_t) dst & 15) == 0 && ((uintptr_t) src_mapped_host & 15) == 0) {
        const int64_t n4 = n >> 2;
        const int blocks = (int) std::min<int64_t>(2048, (n4 + 255) / 256);
        moe_add_mapped4_kernel<<<blocks, 256, 0, cs(stream)>>>(dst, src_mapped_host, n4);
    } else {
        const int blocks = (int) std::min<int64_t>(2048, (n + 255) / 256);
        moe_add_mapped_kernel<<<blocks, 256, 0, cs(stream)>>>(dst, src_mapped_host, n);
    }
    ck("nemochonk_moe_add_mapped");
}

__global__ void moe_sum_add_csr_kernel(const float* __restrict__ down, const int32_t* __restrict__ tok_ids,
                                       const int32_t* __restrict__ offs, const int32_t* __restrict__ ent_row,
                                       const float* __restrict__ ent_w, float* __restrict__ out, int width) {
    const int idx = blockIdx.x;
    const int t = tok_ids[idx];
    const int e0 = offs[idx], e1 = offs[idx + 1];
    for (int col = threadIdx.x; col < width; col += blockDim.x) {
        float acc = 0.f;
        for (int e = e0; e < e1; ++e)
            acc += ent_w[e] * down[(size_t) ent_row[e] * (size_t) width + (size_t) col];
        out[(size_t) t * (size_t) width + (size_t) col] += acc;
    }
}

__global__ void moe_sum_add_csr4_kernel(const float* __restrict__ down, const int32_t* __restrict__ tok_ids,
                                        const int32_t* __restrict__ offs, const int32_t* __restrict__ ent_row,
                                        const float* __restrict__ ent_w, float* __restrict__ out, int width4) {
    const int idx = blockIdx.x;
    const int col = threadIdx.x;
    if (col >= width4) return;
    const int t = tok_ids[idx];
    const int e0 = offs[idx], e1 = offs[idx + 1];
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int e = e0; e < e1; ++e) {
        const float w = ent_w[e];
        const float4 v = reinterpret_cast<const float4*>(down + (size_t) ent_row[e] * (size_t) width4 * 4)[col];
        acc.x += w * v.x;
        acc.y += w * v.y;
        acc.z += w * v.z;
        acc.w += w * v.w;
    }
    float4* const op = reinterpret_cast<float4*>(out + (size_t) t * (size_t) width4 * 4);
    float4 o = op[col];
    o.x += acc.x;
    o.y += acc.y;
    o.z += acc.z;
    o.w += acc.w;
    op[col] = o;
}

void nemochonk_moe_sum_add_csr(const float* down, const int32_t* tok_ids, const int32_t* offs,
                               const int32_t* ent_row, const float* ent_w, float* out, int ntokens, int width,
                               void* stream) {
    if (ntokens <= 0 || width <= 0) return;
    if ((width & 3) == 0 && ((uintptr_t) down & 15) == 0 && ((uintptr_t) out & 15) == 0 && width / 4 <= 1024) {
        const int w4 = width / 4;
        const int threads = w4 < 256 ? w4 : 256;
        if (w4 <= threads) {
            moe_sum_add_csr4_kernel<<<ntokens, threads, 0, cs(stream)>>>(down, tok_ids, offs, ent_row, ent_w, out, w4);
            ck("nemochonk_moe_sum_add_csr");
            return;
        }
    }
    moe_sum_add_csr_kernel<<<ntokens, 256, 0, cs(stream)>>>(down, tok_ids, offs, ent_row, ent_w, out, width);
    ck("nemochonk_moe_sum_add_csr");
}

__device__ __forceinline__ float neo_relu2_clamp(float v, float clamp) {
    if (clamp > 0.f) v = clamp * tanhf(v / clamp);
    if (v < 0.f) v = 0.f;
    return v * v;
}

__global__ void __launch_bounds__(256) neo_quantize_relu2_vec4_kernel(const float* __restrict__ x, long long ld,
                                                                      int K, long long rows, uint32_t* __restrict__ q,
                                                                      float* __restrict__ d, float* __restrict__ ds,
                                                                      float clamp) {
    const long long row = (long long) blockIdx.y * gridDim.x + blockIdx.x;
    if (row >= rows) return;
    const float4* src = (const float4*) (x + row * ld);
    const int n4 = K / 4, nb = K / 32;
    for (int i0 = 0; i0 < n4; i0 += 256) {
        const int i = i0 + threadIdx.x;
        const bool in = i < n4;
        float4 v = in ? src[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        v.x = neo_relu2_clamp(v.x, clamp);
        v.y = neo_relu2_clamp(v.y, clamp);
        v.z = neo_relu2_clamp(v.z, clamp);
        v.w = neo_relu2_clamp(v.w, clamp);
        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float d_inv = 127.0f / amax;
        const int c0 = amax == 0.0f ? 0 : (int) roundf(v.x * d_inv), c1 = amax == 0.0f ? 0 : (int) roundf(v.y * d_inv),
                  c2 = amax == 0.0f ? 0 : (int) roundf(v.z * d_inv), c3 = amax == 0.0f ? 0 : (int) roundf(v.w * d_inv);
        int sum = c0 + c1 + c2 + c3;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        if (!in) continue;
        q[(row * K) / 4 + i] = (uint32_t) (c0 & 255) | ((uint32_t) (c1 & 255) << 8) | ((uint32_t) (c2 & 255) << 16) |
                               ((uint32_t) (c3 & 255) << 24);
        if ((threadIdx.x & 7) == 0) {
            const float scale = amax == 0.0f ? 0.0f : 1.0f / d_inv;
            d[row * nb + i / 8] = scale;
            ds[row * nb + i / 8] = scale * (float) sum;
        }
    }
}

__global__ void __launch_bounds__(256) neo_quantize_relu2_scalar_kernel(const float* __restrict__ x, long long ld,
                                                                       int K, long long rows, uint32_t* __restrict__ q,
                                                                       float* __restrict__ d, float* __restrict__ ds,
                                                                       float clamp) {
    const long long row = (long long) blockIdx.y * gridDim.x + blockIdx.x;
    if (row >= rows) return;
    const float* src = x + row * ld;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = K / 32;
    for (int b = warp; b < nb; b += 8) {
        const float v = neo_relu2_clamp(src[b * 32 + lane], clamp);
        float amax = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float d_inv = 127.0f / amax;
        const int code = amax == 0.0f ? 0 : (int) roundf(v * d_inv);
        int sum = code;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        uint32_t w = (uint32_t) (code & 255) << (8 * (lane & 3));
        w |= __shfl_xor_sync(0xffffffffu, w, 1);
        w |= __shfl_xor_sync(0xffffffffu, w, 2);
        if ((lane & 3) == 0) q[(row * K + b * 32) / 4 + (lane >> 2)] = w;
        if (lane == 0) {
            const float scale = amax == 0.0f ? 0.0f : 1.0f / d_inv;
            d[row * nb + b] = scale;
            ds[row * nb + b] = scale * (float) sum;
        }
    }
}

void nemochonk_quantize_relu2_clamp(const float* x, int64_t ld, int64_t rows, int K, void* xq, float clamp,
                                    void* stream) {
    if (rows <= 0 || K <= 0) return;
    float* d = (float*) ((char*) xq + rows * K);
    float* ds = d + rows * (size_t) (K / 32);
    const unsigned gx = (unsigned) (rows < 32768 ? rows : 32768);
    const dim3 grid(gx, (unsigned) ((rows + gx - 1) / gx));
    if ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u && (ld & 3) == 0)
        neo_quantize_relu2_vec4_kernel<<<grid, 256, 0, cs(stream)>>>((const float*) x, ld, K, rows, (uint32_t*) xq, d, ds,
                                                                    clamp);
    else
        neo_quantize_relu2_scalar_kernel<<<grid, 256, 0, cs(stream)>>>((const float*) x, ld, K, rows, (uint32_t*) xq, d,
                                                                      ds, clamp);
    ck("nemochonk_quantize_relu2_clamp");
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
    (void) tmp;
    if (rows <= 0) return;
    hc_static_read_kernel<<<rows, 256, (size_t) n_embd * sizeof(float), cs(stream)>>>(r, w, norm, out, n_embd, rows,
                                                                                      hc, eps);
    ck("hc_static_read");
}

void hc_static_read2(const float* r, const float* wA, const float* wB, const float* normA, const float* normB,
                     float* outA, float* outB, int n_embd, int rows, int hc, float eps, void* stream) {
    if (rows <= 0) return;
    hc_static_read2_kernel<<<rows, 256, (size_t) 2 * (size_t) n_embd * sizeof(float), cs(stream)>>>(
        r, wA, wB, normA, normB, outA, outB, n_embd, rows, hc, eps);
    ck("hc_static_read2");
}

void hc_static_write_read(const float* update, const float* write_w, const float* mix, float* r, const float* wRead,
                          const float* norm, float* out, int n_embd, int rows, int hc, float eps, void* stream) {
    if (rows <= 0) return;
    hc_static_write_read_kernel<<<rows, 256, (size_t) n_embd * sizeof(float), cs(stream)>>>(
        update, write_w, mix, r, wRead, norm, out, n_embd, rows, hc, eps);
    ck("hc_static_write_read");
}

void hc_static_write(const float* update, const float* write_w, const float* mix, float* r, int n_embd, int rows,
                     int hc, void* stream) {
    if (rows <= 0) return;
    if ((n_embd & 3) == 0) {
        const int n4 = n_embd >> 2;
        hc_static_write_v4_kernel<<<dim3((n4 + 255) / 256, rows), 256, 0, cs(stream)>>>(update, write_w, mix, r, n_embd,
                                                                                       rows, hc);
    } else {
        hc_static_write_kernel<<<dim3(grid(n_embd, 256), rows), 256, 0, cs(stream)>>>(update, write_w, mix, r, n_embd,
                                                                                       rows, hc);
    }
    ck("hc_static_write");
}

void hc_static_write2(const float* update_a, const float* update_b, const float* write_w, const float* mix, float* r,
                      int n_embd, int rows, int hc, void* stream) {
    if (rows <= 0) return;
    if ((n_embd & 3) == 0 && hc <= 8) {
        hc_static_write2_v4_kernel<<<dim3((n_embd / 4 + 255) / 256, rows), 256, 0, cs(stream)>>>(
            update_a, update_b, write_w, mix, r, n_embd, rows, hc);
    } else {
        throw std::runtime_error("hc_static_write2: n_embd must be a multiple of 4 and hc <= 8");
    }
    ck("hc_static_write2");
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
        constexpr int kPrepChunk = 64;
        const int qk_vecs = 4 * heads;
        const int v_vecs = (v_width + 127) / 128;
        const int tasks = (qk_vecs + v_vecs) * ((rows + kPrepChunk - 1) / kPrepChunk);
        gdp_prep_fused_kernel<<<(tasks + 7) / 8, 256, 0, s>>>(q_proj, k_proj, v_proj, conv_w, conv_state, qn, kn, vn,
                                                              rows, heads, kPrepChunk);
        gdp_head_params_kernel<<<grid(rows * heads, 256), 256, 0, s>>>(alpha, beta, a, dt_b, beta_sig, decay, rows,
                                                                       heads, has_decay_min, decay_min);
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
        gdp_rec_shared_kernel<<<heads * 8, 128, 0, s>>>(qn, kn, vn, beta_sig, decay, gate_proj, rec_state, out, rows,
                                                          heads);
    else if (gdp_rec32)
        gdp_rec_warp_kernel<<<heads * 8, 256, 0, s>>>(qn, kn, vn, beta_sig, decay, gate_proj, rec_state, out, rows,
                                                       heads);
    else
        gdp_rec_kernel<<<heads * 4, 256, 0, s>>>(qn, kn, vn, beta_sig, decay, gate_proj, rec_state, out, rows, heads);
    ck("gdp_rec");
    if (gdp_trace) cudaEventRecord(tev[3], s);
    gdp_norm_kernel<<<rows * heads, 64, 0, s>>>(out, gate_proj, ssm_norm, rows, heads, rms_eps);
    ck("gdp_norm");
    if (gdp_trace) {
        cudaEventRecord(tev[4], s);
        cudaEventSynchronize(tev[4]);
        float t[4] = {};
        for (int i = 0; i < 4; ++i) cudaEventElapsedTime(&t[i], tev[i], tev[i + 1]);
        std::fprintf(stderr, "GDPTRACE n=%d prep=%.3f state=%.3f rec=%.3f norm=%.3f\n", rows, t[0], t[1], t[2], t[3]);
    }
}

__global__ void nemo_store_q8_kernel(const float* __restrict__ x, uint8_t* __restrict__ cache, int dim, int row_bytes,
                                     int64_t pos) {
    const int lane = threadIdx.x;
    const int nb = dim >> 5;
    const int gb = blockIdx.x;
    const int row = gb / nb, blk = gb % nb;
    const float v = x[(size_t) row * dim + (size_t) blk * 32 + lane];
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = nemo_q8_clamp_scale(amax);
    const float id = d > 0.f ? 1.0f / d : 0.0f;
    uint8_t* const dst = cache + (size_t) (pos + row) * (size_t) row_bytes;
    dst[(size_t) blk * 32 + lane] = (uint8_t) nemo_q8_code(v, id);
    if (lane == 0) *reinterpret_cast<uint16_t*>(dst + dim + (size_t) blk * 2) = __half_as_ushort(__float2half(d));
}

__global__ void nemo_store_q4_kernel(const float* __restrict__ x, uint8_t* __restrict__ cache, int dim, int row_bytes,
                                     int64_t pos) {
    const int lane = threadIdx.x;
    const int nb = dim >> 5;
    const int gb = blockIdx.x;
    const int row = gb / nb, blk = gb % nb;
    const float v = x[(size_t) row * dim + (size_t) blk * 32 + lane];
    float amax = fabsf(v), mval = v;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float oa = __shfl_xor_sync(0xffffffffu, amax, o);
        const float om = __shfl_xor_sync(0xffffffffu, mval, o);
        if (oa > amax || (oa == amax && om > mval)) {
            amax = oa;
            mval = om;
        }
    }
    const float d = mval / -8.0f;
    const float id = d != 0.f ? 1.0f / d : 0.0f;
    int q = __float2int_rz(v * id + 8.5f);
    q = q < 0 ? 0 : (q > 15 ? 15 : q);
    const int partner = (lane < 16) ? lane + 16 : lane - 16;
    const int qp = __shfl_sync(0xffffffffu, q, partner);
    uint8_t* const dst = cache + (size_t) (pos + row) * (size_t) row_bytes + (size_t) blk * 18;
    if (lane < 16) dst[2 + lane] = (uint8_t) (q | (qp << 4));
    if (lane == 0) *reinterpret_cast<uint16_t*>(dst) = __half_as_ushort(__float2half(d));
}

void nemochonk_store_kv(const float* x, void* cache, int dim, int64_t pos, int rows, NemoKvFormat fmt, void* stream) {
    if (rows <= 0) return;
    if ((dim & 31) != 0) throw std::invalid_argument("nemochonk_store_kv: dim must be a multiple of 32");
    if (fmt == NemoKvFormat::kFp16) {
        store_f16(x, reinterpret_cast<uint16_t*>(cache), dim, pos, rows, stream);
        return;
    }
    const int row_bytes = (int) nemochonk_kv_row_bytes(dim, fmt);
    const int nb = dim >> 5;
    const unsigned blocks = (unsigned) (rows * (int64_t) nb);
    if (fmt == NemoKvFormat::kQ8_0)
        nemo_store_q8_kernel<<<blocks, 32, 0, cs(stream)>>>(x, reinterpret_cast<uint8_t*>(cache), dim, row_bytes, pos);
    else
        nemo_store_q4_kernel<<<blocks, 32, 0, cs(stream)>>>(x, reinterpret_cast<uint8_t*>(cache), dim, row_bytes, pos);
    ck("nemochonk_store_kv");
}

template <int FMT>
void nemo_attend_impl(const float* q, const uint8_t* k_cache, const uint8_t* v_cache, size_t row_bytes,
                      const int32_t* sel, const int32_t* sel_n, int sel_stride, int64_t pos, int rows, float* out,
                      int dim, int n_head, float scale, void* stream, float* split_scratch, size_t split_floats,
                      bool sel_active) {
    static const bool tf_on = [] {
        const char* v = std::getenv("STRATA_ATTN_TF");
        return !(v && v[0] == '0');
    }();
    if (tf_on && rows > 8 && dim == 256 && n_head == 16) {
        // Single-pass online-softmax kernel on SM80+ (explicit m16n8k16 accumulator layout); the two-pass WMMA
        // kernels stay as the pre-SM80 path.
        static std::atomic<int> online_attr[64];
        int dev = 0, major = 0;
        bool online_ok = cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64 &&
                         cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                         major >= 8;
        if (online_ok) {
            int st = online_attr[dev].load(std::memory_order_acquire);
            if (st == 0) {
                if (cudaFuncSetAttribute(nemochonk_attend_online_kernel<FMT>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         (int) sizeof(NemochonkAttnOnlineShared)) == cudaSuccess)
                    st = 1;
                else {
                    (void) cudaGetLastError();
                    st = -1;
                }
                online_attr[dev].store(st, std::memory_order_release);
            }
            online_ok = st == 1;
        } else {
            (void) cudaGetLastError();
        }
        if (online_ok) {
            nemochonk_attend_online_kernel<FMT><<<rows, 256, sizeof(NemochonkAttnOnlineShared), cs(stream)>>>(
                q, k_cache, v_cache, row_bytes, sel_active ? sel : nullptr, sel_active ? sel_n : nullptr, sel_stride,
                pos, rows, out, scale);
            ck("nemochonk_attend_online");
            return;
        }
        if (!sel_active) {
            nemochonk_attend_tf_kernel<FMT><<<(rows + 1) / 2, 256, 0, cs(stream)>>>(
                q, k_cache, v_cache, row_bytes, rows, pos, out, scale);
            ck("nemochonk_attend_tf");
        } else {
            nemochonk_attend_tf_sel_kernel<FMT><<<rows, 256, 0, cs(stream)>>>(
                q, k_cache, v_cache, row_bytes, sel, sel_n, sel_stride, pos, rows, out, scale);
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
            nemochonk_attend_split_kernel<N, FMT><<<dim3(rows, splits), 256, 0, cs(stream)>>>(                 \
                q, k_cache, v_cache, row_bytes, sel, sel_n, sel_stride, pos, rows, dim, n_head, scale, splits,  \
                split_scratch);                                                                                 \
            nemochonk_attend_merge_kernel<N><<<rows, 256, 0, cs(stream)>>>(split_scratch, splits, out, rows,    \
                                                                           dim, n_head);                        \
        } else {                                                                                                \
            nemochonk_attend_kernel<N, FMT><<<rows, 256, 0, cs(stream)>>>(                                     \
                q, k_cache, v_cache, row_bytes, sel, sel_n, sel_stride, pos, rows, out, dim, n_head, scale);    \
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

void nemochonk_attend(const float* q, const void* k_cache, const void* v_cache, NemoKvFormat fmt, const int32_t* sel,
                      const int32_t* sel_n, int sel_stride, int64_t pos, int rows, float* out, int dim, int n_head,
                      float scale, void* stream, float* split_scratch, size_t split_floats, bool sel_active) {
    if (rows <= 0) return;
    if (dim % 32 != 0 || dim > 256 || n_head % 2 != 0 || n_head > 16)
        throw std::invalid_argument("nemochonk_attend: dim must be a multiple of 32 up to 256 and heads even up to 16");
    const size_t row_bytes = nemochonk_kv_row_bytes(dim, fmt);
    const uint8_t* const kc = reinterpret_cast<const uint8_t*>(k_cache);
    const uint8_t* const vc = reinterpret_cast<const uint8_t*>(v_cache);
    switch (fmt) {
        case NemoKvFormat::kQ8_0:
            nemo_attend_impl<1>(q, kc, vc, row_bytes, sel, sel_n, sel_stride, pos, rows, out, dim, n_head, scale,
                                stream, split_scratch, split_floats, sel_active);
            break;
        case NemoKvFormat::kQ4_0:
            nemo_attend_impl<2>(q, kc, vc, row_bytes, sel, sel_n, sel_stride, pos, rows, out, dim, n_head, scale,
                                stream, split_scratch, split_floats, sel_active);
            break;
        default:
            nemo_attend_impl<0>(q, kc, vc, row_bytes, sel, sel_n, sel_stride, pos, rows, out, dim, n_head, scale,
                                stream, split_scratch, split_floats, sel_active);
            break;
    }
}

void nemochonk_idx_select_row(const float* q_row, const float* w_row, const void* k_cache, NemoKvFormat fmt,
                              float* score_buf, int32_t* sel_row, int32_t* n_out, int64_t pos_row, int top_k, int dim,
                              int heads, float wscale, void* stream) {
    if (pos_row < 0) throw std::invalid_argument("nemochonk_idx_select_row: negative position");
    if (dim != 128 || heads > 4) throw std::invalid_argument("nemochonk_idx_select_row: dim 128 and <= 4 heads");
    const size_t row_bytes = nemochonk_kv_row_bytes(dim, fmt);
    const uint8_t* const kc = reinterpret_cast<const uint8_t*>(k_cache);
    if (fmt == NemoKvFormat::kQ8_0)
        idx_select_row_kernel<1><<<1, 256, 0, cs(stream)>>>(q_row, w_row, kc, row_bytes, score_buf, sel_row, n_out,
                                                                  (int) pos_row, top_k, dim, heads, wscale);
    else if (fmt == NemoKvFormat::kQ4_0)
        idx_select_row_kernel<2><<<1, 256, 0, cs(stream)>>>(q_row, w_row, kc, row_bytes, score_buf, sel_row, n_out,
                                                                  (int) pos_row, top_k, dim, heads, wscale);
    else
        idx_select_row_kernel<0><<<1, 256, 0, cs(stream)>>>(q_row, w_row, kc, row_bytes, score_buf, sel_row, n_out,
                                                                  (int) pos_row, top_k, dim, heads, wscale);
    ck("nemochonk_idx_select_row");
}

template <int FMT>
void nemo_idx_select_rows_impl(const float* q_rows, const float* w_rows, const uint8_t* kc, size_t row_bytes,
                               float* score_ws, int32_t* sel_rows, int32_t* sel_n, int rows, int64_t base_pos,
                               int top_k, int dim, int heads, float wscale, int sel_stride, int score_stride,
                               void* stream, bool spread) {
    if ((rows == 1 || spread) && base_pos + 1 >= 256) {
        const int nkeys = (int) (base_pos + rows);   // the last row's
        int blocks = (nkeys + 127) / 128;
        if (blocks < 1) blocks = 1;
        if (blocks > 64) blocks = 64;
        idx_score_dec_kernel<FMT><<<dim3(blocks, rows), 256, 0, cs(stream)>>>(
            q_rows, w_rows, kc, row_bytes, score_ws, rows, base_pos, dim, heads, wscale, score_stride);
        ck("nemochonk_idx_score_dec");
        for (int r = 0; r < rows; ++r)
            idx_topk_row_kernel<<<1, 256, 0, cs(stream)>>>(score_ws + (size_t) r * score_stride,
                                                           sel_rows + (size_t) r * sel_stride, sel_n + r,
                                                           (int) (base_pos + r + 1), top_k);
        ck("nemochonk_idx_topk_row");
        return;
    }
    idx_select_rows_kernel<FMT><<<rows, 256, 0, cs(stream)>>>(
        q_rows, w_rows, kc, row_bytes, score_ws, sel_rows, sel_n, rows, base_pos, top_k, dim, heads, wscale, sel_stride,
        score_stride);
    ck("nemochonk_idx_select_rows");
}

void nemochonk_idx_select_rows(const float* q_rows, const float* w_rows, const void* k_cache, NemoKvFormat fmt,
                               float* score_ws, int32_t* sel_rows, int32_t* sel_n, int rows, int64_t base_pos, int top_k,
                               int dim, int heads, float wscale, int sel_stride, int score_stride, void* stream,
                               bool spread) {
    if (rows <= 0) return;
    if (base_pos < 0 || dim != 128 || heads <= 0 || heads > 4 || sel_stride < top_k || score_stride <= 0)
        throw std::invalid_argument("nemochonk_idx_select_rows: invalid geometry");
    const size_t row_bytes = nemochonk_kv_row_bytes(dim, fmt);
    const uint8_t* const kc = reinterpret_cast<const uint8_t*>(k_cache);
    if (fmt == NemoKvFormat::kQ8_0)
        nemo_idx_select_rows_impl<1>(q_rows, w_rows, kc, row_bytes, score_ws, sel_rows, sel_n, rows, base_pos, top_k,
                                     dim, heads, wscale, sel_stride, score_stride, stream, spread);
    else if (fmt == NemoKvFormat::kQ4_0)
        nemo_idx_select_rows_impl<2>(q_rows, w_rows, kc, row_bytes, score_ws, sel_rows, sel_n, rows, base_pos, top_k,
                                     dim, heads, wscale, sel_stride, score_stride, stream, spread);
    else
        nemo_idx_select_rows_impl<0>(q_rows, w_rows, kc, row_bytes, score_ws, sel_rows, sel_n, rows, base_pos, top_k,
                                     dim, heads, wscale, sel_stride, score_stride, stream, spread);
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


// Copies the whole single-up batch metadata (bounds/from/token rows/sum CSR/expert offsets) from mapped pinned host
// buffers into device buffers in one launch, so the metadata never waits behind the weight-upload copy stream.
__global__ void copy_batch_meta_kernel(int32_t* __restrict__ db, int nb, int32_t* __restrict__ df, int nf,
                                       int32_t* __restrict__ du, float* __restrict__ dw, int nsw,
                                       int32_t* __restrict__ dst, int32_t* __restrict__ dso, int nst, int nso,
                                       int64_t* __restrict__ dau, int64_t* __restrict__ dad, int nat,
                                       const int32_t* __restrict__ hb, const int32_t* __restrict__ hf,
                                       const int32_t* __restrict__ hu, const float* __restrict__ hw,
                                       const int32_t* __restrict__ hst, const int32_t* __restrict__ hso,
                                       const int64_t* __restrict__ hau, const int64_t* __restrict__ had) {
    const int stride = gridDim.x * blockDim.x;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    for (int i = tid; i < nb; i += stride) db[i] = hb[i];
    for (int i = tid; i < nf; i += stride) df[i] = hf[i];
    for (int i = tid; i < nsw; i += stride) {
        du[i] = hu[i];
        dw[i] = hw[i];
    }
    for (int i = tid; i < nst; i += stride) dst[i] = hst[i];
    for (int i = tid; i < nso; i += stride) dso[i] = hso[i];
    for (int i = tid; i < nat; i += stride) {
        dau[i] = hau[i];
        dad[i] = had[i];
    }
}

void nemochonk_copy_batch_meta(int32_t* d_bounds, int n_bounds, int32_t* d_from, int n_from, int32_t* d_tok_use,
                               float* d_tok_w, int n_sum_ent, int32_t* d_sum_tok, int32_t* d_sum_off, int n_sum_tok,
                               int n_sum_off, int64_t* d_at_up, int64_t* d_at_dn, int n_at,
                               const int32_t* h_bounds, const int32_t* h_from, const int32_t* h_tok_use,
                               const float* h_tok_w, const int32_t* h_sum_tok, const int32_t* h_sum_off,
                               const int64_t* h_at_up, const int64_t* h_at_dn, void* stream) {
    if (n_bounds <= 0 && n_from <= 0 && n_sum_ent <= 0 && n_sum_tok <= 0 && n_sum_off <= 0 && n_at <= 0) return;
    copy_batch_meta_kernel<<<64, 256, 0, cs(stream)>>>(d_bounds, n_bounds, d_from, n_from, d_tok_use, d_tok_w,
                                                       n_sum_ent, d_sum_tok, d_sum_off, n_sum_tok, n_sum_off, d_at_up,
                                                       d_at_dn, n_at, h_bounds, h_from, h_tok_use, h_tok_w, h_sum_tok,
                                                       h_sum_off, h_at_up, h_at_dn);
    ck("nemochonk_copy_batch_meta");
}

}  // namespace strata::poly

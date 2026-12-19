// src/poly/expert_card.cpp - the second card's routed experts (expert_card.hpp) and Engine::fill_expert_card().
#include "expert_card.hpp"

#include "engine.hpp"
#include "gguf_types.hpp"
#include "vram_physical.hpp"
#include "runtime.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"
#include "strata/poly/nemochonk_kernels.hpp"

#include <cuda_runtime.h>
#include <cstdio>

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <string>

namespace strata::poly {

namespace {
// The calls below run on the expert card and leave the caller's card current again.
struct OnDevice {
    int home = 0;
    explicit OnDevice(int dev) {
        ck(cudaGetDevice(&home), "--expert-gpu");
        ck(cudaSetDevice(dev), "--expert-gpu");
    }
    ~OnDevice() { cudaSetDevice(home); }
};
}  // namespace

ExpertCard::ExpertCard(int device, int n_layer, int n_expert, int n_embd, int n_ff)
    : device_(device), n_layer_(n_layer), n_expert_(n_expert), n_embd_(n_embd), n_ff_(n_ff) {
    slots_.assign((size_t) n_layer * (size_t) n_expert, nullptr);
    s_gate_.assign((size_t) n_layer, nullptr);
    s_up_.assign((size_t) n_layer, nullptr);
    p_e0_.assign((size_t) n_layer, 0);
    p_cnt_.assign((size_t) n_layer, 0);
    p_at_.assign((size_t) n_layer, nullptr);
    OnDevice on(device_);
    cudaStream_t s = nullptr;
    ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "--expert-gpu stream");
    stream_ = s;
    cudaStream_t sh = nullptr, sd = nullptr;
    ck(cudaStreamCreateWithFlags(&sh, cudaStreamNonBlocking), "--expert-gpu copy-in stream");
    ck(cudaStreamCreateWithFlags(&sd, cudaStreamNonBlocking), "--expert-gpu copy-out stream");
    cp_h2d_ = sh;
    cp_d_ = sd;
    const size_t ff = (size_t) n_ff, row = (size_t) n_embd;
    ck(cudaMalloc((void**) &xf_, (size_t) kCpuRows * row * sizeof(float)), "--expert-gpu scratch");
    ck(cudaMalloc(&xq_, kernels::native_q8_1_bytes(n_embd) * (size_t) kCpuRows), "--expert-gpu scratch");
    ck(cudaMalloc((void**) &g_, (size_t) kSlots * 2 * ff * sizeof(float)), "--expert-gpu scratch");
    ck(cudaMalloc((void**) &h_, (size_t) kSlots * ff * sizeof(float)), "--expert-gpu scratch");
    ck(cudaMalloc(&q8_, kernels::native_q8_1_bytes(n_ff) * (size_t) kSlots), "--expert-gpu scratch");
    ck(cudaMalloc((void**) &d_, (size_t) kSumRows * row * sizeof(float)), "--expert-gpu scratch");
    ck(cudaMalloc((void**) &acc_, (size_t) kCpuRows * row * sizeof(float)), "--expert-gpu scratch");
    ck(cudaMallocHost((void**) &out_, (size_t) kCpuRows * row * sizeof(float)), "--expert-gpu scratch");
}

ExpertCard::~ExpertCard() {
    int home = 0;
    if (cudaGetDevice(&home) != cudaSuccess) return;
    cudaSetDevice(device_);
    if (stream_) cudaStreamSynchronize((cudaStream_t) stream_);
    if (cp_h2d_) cudaStreamSynchronize((cudaStream_t) cp_h2d_);
    if (cp_d_) cudaStreamSynchronize((cudaStream_t) cp_d_);
    for (void* p : {(void*) xf_, xq_, (void*) g_, (void*) h_, q8_, (void*) d_, (void*) acc_, (void*) arena_})
        if (p) cudaFree(p);
    for (float* p : s_gate_)
        if (p) cudaFree(p);
    for (float* p : s_up_)
        if (p) cudaFree(p);
    for (int64_t* p : p_at_)
        if (p) cudaFree(p);
    for (void* p : {p_xq_up_, p_up_out_, p_xq_down_, p_down_out_, p_bounds_, p_from_, p_tok_use_, p_tok_w_, p_at_chunk_,
                    p_xq_up2_[0], p_xq_up2_[1], p_bounds2_[0], p_bounds2_[1], p_from2_[0], p_from2_[1],
                    p_tok_use2_[0], p_tok_use2_[1], p_tok_w2_[0], p_tok_w2_[1], p_at_chunk2_[0], p_at_chunk2_[1],
                    p_partial2_[0], p_partial2_[1]})
        if (p) cudaFree(p);
    for (void* e : {in_ev_[0], in_ev_[1], comp_ev_[0], comp_ev_[1], d2h_ev_[0], d2h_ev_[1]})
        if (e) cudaEventDestroy((cudaEvent_t) e);
    if (prompt_done_ev_) cudaEventDestroy((cudaEvent_t) prompt_done_ev_);
    if (out_) cudaFreeHost(out_);
    if (stream_) cudaStreamDestroy((cudaStream_t) stream_);
    if (cp_h2d_) cudaStreamDestroy((cudaStream_t) cp_h2d_);
    if (cp_d_) cudaStreamDestroy((cudaStream_t) cp_d_);
    cudaSetDevice(home);
}

size_t ExpertCard::claim(int reserve_mib, size_t most) {
    OnDevice on(device_);
    size_t free_b = 0, total_b = 0;
    ck(cudaMemGetInfo(&free_b, &total_b), "--expert-gpu");
    free_b = sizing_free_bytes(free_b);   // --vram-physical: the card's own free VRAM (NVML)
    const size_t reserve = (size_t) std::max(reserve_mib, 0) << 20;
    if (free_b <= reserve + kTail || most == 0) return 0;
    arena_bytes_ = std::min(free_b - reserve - kTail, most);
    ck(cudaMalloc((void**) &arena_, arena_bytes_ + kTail), "--expert-gpu experts");
    ck(cudaMemset(arena_, 0, arena_bytes_ + kTail), "--expert-gpu experts");   // the slots' tails stay zero (kTail)
    return arena_bytes_;
}

bool ExpertCard::put(const Layer& L, int il, int e, size_t slot_bytes) {
    if (used_ + slot_bytes > arena_bytes_) return false;
    OnDevice on(device_);
    uint8_t* s = arena_ + used_;
    const size_t x = (size_t) e;
    ck(cudaMemcpy(s, L.exp_gate + x * L.gu_stride, L.gu_bytes, cudaMemcpyHostToDevice), "--expert-gpu experts");
    ck(cudaMemcpy(s + L.gu_bytes, L.exp_up + x * L.u_stride, L.u_bytes, cudaMemcpyHostToDevice), "--expert-gpu experts");
    ck(cudaMemcpy(s + L.gu2(), L.exp_down + x * L.d_bytes, L.d_bytes, cudaMemcpyHostToDevice), "--expert-gpu experts");
    used_ += slot_bytes;
    slots_[(size_t) il * (size_t) n_expert_ + x] = s;
    ++held_;
    return true;
}

// Called once after fill_expert_card()'s puts: records each layer's contiguous held-expert range and its device
// byte-offset table from arena_ (multiples of 16; same offsets serve up and down with the down base shifted).
void ExpertCard::build_prompt_index() {
    p_e0_.assign((size_t) n_layer_, 0);
    p_cnt_.assign((size_t) n_layer_, 0);
    p_ids_.assign((size_t) n_layer_, {});
    p_at_.assign((size_t) n_layer_, nullptr);
    p_at_host_.assign((size_t) n_layer_, {});
    OnDevice on(device_);
    for (int il = 0; il < n_layer_; ++il) {
        std::vector<int> ids;
        for (int e = 0; e < n_expert_; ++e) {
            const uint8_t* const s = slots_[(size_t) il * (size_t) n_expert_ + (size_t) e];
            if (s) ids.push_back(e);
        }
        if (ids.empty() || !arena_) continue;
        const int cnt = (int) ids.size();
        std::vector<int64_t> off((size_t) cnt);
        for (int j = 0; j < cnt; ++j)
            off[(size_t) j] = (int64_t) (slots_[(size_t) il * (size_t) n_expert_ + (size_t) ids[(size_t) j]] - arena_);
        int64_t* d = nullptr;
        if (cudaMalloc((void**) &d, (size_t) cnt * sizeof(int64_t)) != cudaSuccess) {
            (void) cudaGetLastError();
            continue;
        }
        if (cudaMemcpy(d, off.data(), (size_t) cnt * sizeof(int64_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            (void) cudaGetLastError();
            cudaFree(d);
            continue;
        }
        p_at_[(size_t) il] = d;
        p_at_host_[(size_t) il] = off;
        p_e0_[(size_t) il] = ids[0];
        p_cnt_[(size_t) il] = cnt;
        p_ids_[(size_t) il] = std::move(ids);
    }
}

bool ExpertCard::prompt_ensure(int max_rows, int max_tokens, int ein, int eout, int nff) {
    if (!arena_ || max_rows <= 0 || max_tokens <= 0 || ein <= 0 || eout <= 0 || nff <= 0) return false;
    if (p_ready_ && max_rows <= (int) p_max_rows_ && max_tokens <= (int) p_max_tokens_ && ein == p_ein_ &&
        eout == p_eout_ && nff == p_nff_)
        return true;
    OnDevice on(device_);
    if (!prompt_done_ev_) {
        cudaEvent_t ev = nullptr;
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        prompt_done_ev_ = ev;
    }
    const size_t xq_up = (size_t) max_tokens * (size_t) ein * 5 / 4 + 256;
    const size_t up_out = (size_t) max_rows * (size_t) nff * sizeof(float);
    const size_t xq_dn = (size_t) max_rows * (size_t) nff * 5 / 4 + 256;
    const size_t down_out = (size_t) max_rows * (size_t) eout * sizeof(float);
    const size_t chunk_cap = (size_t) n_expert_ + (size_t) max_rows / 128 + 64;
    p_chunk_cap_ = chunk_cap;
    const size_t bbytes = (chunk_cap + 1) * sizeof(int32_t);
    const size_t fbytes = (size_t) max_rows * sizeof(int32_t);
    // The token-use tables hold max_tokens x up to 32 experts a token (used <= kMaxUsed): independent of max_rows,
    // which bounds the second card's expert rows (as many as its prompt scratch fits).
    const size_t tbytes = (size_t) max_tokens * 32u * sizeof(int32_t);
    const size_t twbytes = (size_t) max_tokens * 32u * sizeof(float);
    auto alloc = [&](void*& p, size_t bytes) {
        if (p) {
            cudaFree(p);
            p = nullptr;
        }
        if (cudaMalloc(&p, bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            p = nullptr;
            return false;
        }
        return true;
    };
    bool ok = alloc(p_xq_up_, xq_up);
    ok = ok && alloc(p_up_out_, up_out);
    ok = ok && alloc(p_xq_down_, xq_dn);
    ok = ok && alloc(p_down_out_, down_out);
    ok = ok && alloc(p_bounds_, bbytes);
    ok = ok && alloc(p_from_, fbytes);
    ok = ok && alloc(p_tok_use_, tbytes);
    ok = ok && alloc(p_tok_w_, twbytes);
    ok = ok && alloc(p_at_chunk_, chunk_cap * sizeof(int64_t));
    p_at_cap_ = ok ? chunk_cap : 0;
    const size_t pbytes = (size_t) max_tokens * (size_t) eout * sizeof(float);
    if (ok) {
        for (int b = 0; b < 2 && ok; ++b) {
            ok = alloc(p_xq_up2_[b], xq_up) && alloc(p_bounds2_[b], bbytes) && alloc(p_from2_[b], fbytes) &&
                 alloc(p_tok_use2_[b], tbytes) && alloc(p_tok_w2_[b], twbytes) &&
                 alloc(p_at_chunk2_[b], chunk_cap * sizeof(int64_t)) && alloc(p_partial2_[b], pbytes);
        }
    }
    if (ok) {
        void* evs[6] = {};
        bool eok = true;
        for (int i = 0; i < 6 && eok; ++i) {
            if (cudaEventCreateWithFlags((cudaEvent_t*) &evs[i], cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                eok = false;
            }
        }
        if (eok) {
            for (int b = 0; b < 2; ++b) {
                if (in_ev_[b]) cudaEventDestroy((cudaEvent_t) in_ev_[b]);
                if (comp_ev_[b]) cudaEventDestroy((cudaEvent_t) comp_ev_[b]);
                if (d2h_ev_[b]) cudaEventDestroy((cudaEvent_t) d2h_ev_[b]);
                in_ev_[b] = evs[b];
                comp_ev_[b] = evs[2 + b];
                d2h_ev_[b] = evs[4 + b];
                cudaEventRecord((cudaEvent_t) in_ev_[b], (cudaStream_t) cp_h2d_);
                cudaEventRecord((cudaEvent_t) comp_ev_[b], (cudaStream_t) stream_);
                cudaEventRecord((cudaEvent_t) d2h_ev_[b], (cudaStream_t) cp_d_);
            }
            p_buf_seq_ = 0;
        } else {
            for (void* e : evs)
                if (e) cudaEventDestroy((cudaEvent_t) e);
            ok = false;
        }
    }
    if (!ok) {
        for (void* p : {p_xq_up_, p_up_out_, p_xq_down_, p_down_out_, p_bounds_, p_from_, p_tok_use_, p_tok_w_, p_at_chunk_,
                        p_xq_up2_[0], p_xq_up2_[1], p_bounds2_[0], p_bounds2_[1], p_from2_[0], p_from2_[1],
                        p_tok_use2_[0], p_tok_use2_[1], p_tok_w2_[0], p_tok_w2_[1], p_at_chunk2_[0], p_at_chunk2_[1],
                        p_partial2_[0], p_partial2_[1]})
            if (p) cudaFree(p);
        p_xq_up_ = p_up_out_ = p_xq_down_ = p_down_out_ = p_bounds_ = p_from_ = p_tok_use_ = p_tok_w_ = p_at_chunk_ = nullptr;
        for (int b = 0; b < 2; ++b)
            p_xq_up2_[b] = p_bounds2_[b] = p_from2_[b] = p_tok_use2_[b] = p_tok_w2_[b] = p_at_chunk2_[b] =
                p_partial2_[b] = nullptr;
        p_ready_ = false;
        return false;
    }
    p_max_rows_ = (size_t) max_rows;
    p_max_tokens_ = (size_t) max_tokens;
    p_ein_ = ein;
    p_eout_ = eout;
    p_nff_ = nff;
    p_ready_ = true;
    return true;
}

bool ExpertCard::prompt_start(const Layer& L, int il, int m, int k_e, int R_e, int max_rows_e, const void* xq_up_host,
                              size_t xq_up_bytes, const int32_t* bounds_host, const int32_t* from_host,
                              const int32_t* tok_use_host, const float* tok_w_host, int used, void* ready_ev,
                              float* partial_host, const int64_t* at_host, int n_buckets, const int* b_e0,
                              const int* b_nm, const int* b_max_rows) {
    if (!p_ready_ || il < 0 || il >= n_layer_ || !p_at_[(size_t) il] || k_e <= 0 || m <= 0 || R_e <= 0 ||
        R_e > (int) p_max_rows_ || m > (int) p_max_tokens_ || used <= 0 || used > 32 ||
        !xq_up_host || !bounds_host || !from_host || !tok_use_host || !tok_w_host || !ready_ev || !partial_host)
        return false;
    OnDevice on(device_);
    cudaStream_t st = (cudaStream_t) stream_;
    const bool bucketed = at_host != nullptr && n_buckets > 0 && b_e0 && b_nm && b_max_rows;
    int n_chunks = k_e;
    if (bucketed)
        n_chunks = b_e0[n_buckets - 1] + b_nm[n_buckets - 1];
    const int64_t* at_dev = (const int64_t*) p_at_[(size_t) il];
    cudaError_t e = cudaSuccess;
    void *pu_bounds = p_bounds_, *pu_from = p_from_, *pu_tu = p_tok_use_, *pu_tw = p_tok_w_, *pu_xq = p_xq_up_;
    void *pu_at = p_at_chunk_;
    float* partial_dev = nullptr;
    int buf = 0;
    cudaStream_t cp_in = (cudaStream_t) cp_h2d_, cp_out = (cudaStream_t) cp_d_;
    if (bucketed) {
        if ((size_t) n_chunks > p_at_cap_ || !p_bounds2_[0] || !in_ev_[0]) {
            (void) cudaGetLastError();
            return false;
        }
        buf = p_buf_seq_++ & 1;
        pu_bounds = p_bounds2_[buf];
        pu_from = p_from2_[buf];
        pu_tu = p_tok_use2_[buf];
        pu_tw = p_tok_w2_[buf];
        pu_xq = p_xq_up2_[buf];
        pu_at = p_at_chunk2_[buf];
        partial_dev = (float*) p_partial2_[buf];
        e = cudaStreamWaitEvent(cp_in, (cudaEvent_t) comp_ev_[buf], 0);
        if (e == cudaSuccess) e = cudaStreamWaitEvent(cp_in, (cudaEvent_t) ready_ev, 0);
        if (e == cudaSuccess)
            e = cudaMemcpyAsync(pu_bounds, bounds_host, (size_t) (n_chunks + 1) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, cp_in);
        if (e == cudaSuccess)
            e = cudaMemcpyAsync(pu_from, from_host, (size_t) R_e * sizeof(int32_t), cudaMemcpyHostToDevice, cp_in);
        if (e == cudaSuccess)
            e = cudaMemcpyAsync(pu_tu, tok_use_host, (size_t) m * (size_t) used * sizeof(int32_t),
                                cudaMemcpyHostToDevice, cp_in);
        if (e == cudaSuccess)
            e = cudaMemcpyAsync(pu_tw, tok_w_host, (size_t) m * (size_t) used * sizeof(float),
                                cudaMemcpyHostToDevice, cp_in);
        if (e == cudaSuccess)
            e = cudaMemcpyAsync(pu_xq, xq_up_host, xq_up_bytes, cudaMemcpyHostToDevice, cp_in);
        if (e == cudaSuccess)
            e = cudaMemcpyAsync(pu_at, at_host, (size_t) n_chunks * sizeof(int64_t), cudaMemcpyHostToDevice, cp_in);
        if (e == cudaSuccess) e = cudaEventRecord((cudaEvent_t) in_ev_[buf], cp_in);
        if (e == cudaSuccess) e = cudaStreamWaitEvent(st, (cudaEvent_t) in_ev_[buf], 0);
        if (e == cudaSuccess) e = cudaStreamWaitEvent(st, (cudaEvent_t) d2h_ev_[buf], 0);
        at_dev = (const int64_t*) pu_at;
    } else {
        e = cudaStreamWaitEvent(st, (cudaEvent_t) ready_ev, 0);
        if (e == cudaSuccess)
            e = cudaMemcpyAsync(p_bounds_, bounds_host, (size_t) (n_chunks + 1) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, st);
        if (e == cudaSuccess)
            e = cudaMemcpyAsync(p_from_, from_host, (size_t) R_e * sizeof(int32_t), cudaMemcpyHostToDevice, st);
        if (e == cudaSuccess)
            e = cudaMemcpyAsync(p_tok_use_, tok_use_host, (size_t) m * (size_t) used * sizeof(int32_t),
                                cudaMemcpyHostToDevice, st);
        if (e == cudaSuccess)
            e = cudaMemcpyAsync(p_tok_w_, tok_w_host, (size_t) m * (size_t) used * sizeof(float),
                                cudaMemcpyHostToDevice, st);
        if (e == cudaSuccess) e = cudaMemcpyAsync(p_xq_up_, xq_up_host, xq_up_bytes, cudaMemcpyHostToDevice, st);
        partial_dev = (float*) p_up_out_;
    }
    bool ok = e == cudaSuccess;
    if (ok && bucketed) {
        for (int b = 0; b < n_buckets && ok; ++b) {
            const int be = b_e0[b], bn = b_nm[b], bm = b_max_rows[b];
            ok = kernels::gemm_iq_i8_grouped((int) L.gu_type, (const void*) arena_, 0, n_ff_, p_ein_, pu_xq, m,
                                             (const int32_t*) pu_bounds + be, bn, bm, nullptr, (float*) p_up_out_, n_ff_,
                                             st, (const int32_t*) pu_from, at_dev + be);
        }
    } else if (ok) {
        ok = kernels::gemm_iq_i8_grouped((int) L.gu_type, (const void*) arena_, 0, n_ff_, p_ein_, pu_xq, m,
                                         (const int32_t*) pu_bounds, k_e, max_rows_e, nullptr, (float*) p_up_out_, n_ff_,
                                         st, (const int32_t*) pu_from, at_dev);
    }
    if (ok)
        nemochonk_quantize_relu2_clamp((const float*) p_up_out_, n_ff_, R_e, n_ff_, p_xq_down_, L.relu_clamp, st);
    if (ok && bucketed) {
        for (int b = 0; b < n_buckets && ok; ++b) {
            const int be = b_e0[b], bn = b_nm[b], bm = b_max_rows[b];
            ok = kernels::gemm_iq_i8_grouped((int) L.d_type, (const void*) ((const uint8_t*) arena_ + L.gu2()), 0,
                                             p_eout_, n_ff_, p_xq_down_, R_e, (const int32_t*) pu_bounds + be, bn, bm,
                                             nullptr, (float*) p_down_out_, p_eout_, st, nullptr, at_dev + be);
        }
    } else if (ok) {
        ok = kernels::gemm_iq_i8_grouped((int) L.d_type, (const void*) ((const uint8_t*) arena_ + L.gu2()), 0, p_eout_,
                                         n_ff_, p_xq_down_, R_e, (const int32_t*) pu_bounds, k_e, max_rows_e, nullptr,
                                         (float*) p_down_out_, p_eout_, st, nullptr, at_dev);
    }
    if (bucketed) {
        if (ok)
            nemochonk_ecard_sum_rows(partial_dev, (const float*) p_down_out_, (const int32_t*) pu_tu,
                                     (const float*) pu_tw, m, used, p_eout_, R_e, st);
        if (ok && cudaEventRecord((cudaEvent_t) comp_ev_[buf], st) != cudaSuccess) ok = false;
        if (ok && cudaStreamWaitEvent(cp_out, (cudaEvent_t) comp_ev_[buf], 0) != cudaSuccess) ok = false;
        if (ok && cudaMemcpyAsync(partial_host, partial_dev, (size_t) m * (size_t) p_eout_ * sizeof(float),
                                  cudaMemcpyDeviceToHost, cp_out) != cudaSuccess)
            ok = false;
        if (ok && cudaEventRecord((cudaEvent_t) d2h_ev_[buf], cp_out) != cudaSuccess) ok = false;
        if (!ok) {
            (void) cudaGetLastError();
            return false;
        }
        return true;
    }
    if (ok)
        nemochonk_ecard_sum_rows(partial_dev, (const float*) p_down_out_, (const int32_t*) pu_tu,
                                 (const float*) pu_tw, m, used, p_eout_, R_e, st);
    if (ok && e == cudaSuccess)
        e = cudaMemcpyAsync(partial_host, partial_dev, (size_t) m * (size_t) p_eout_ * sizeof(float),
                            cudaMemcpyDeviceToHost, st);
    if (ok && e == cudaSuccess) e = cudaEventRecord((cudaEvent_t) prompt_done_ev_, st);
    if (!ok || e != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

void ExpertCard::scales(int il, const std::vector<float>& gate, const std::vector<float>& up) {
    OnDevice on(device_);
    const auto copy = [&](const std::vector<float>& v, float*& to) {
        if (v.empty() || to) return;
        ck(cudaMalloc((void**) &to, v.size() * sizeof(float)), "--expert-gpu scales");
        ck(cudaMemcpy(to, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice), "--expert-gpu scales");
    };
    copy(gate, s_gate_[(size_t) il]);
    copy(up, s_up_[(size_t) il]);
}

// What Engine::moe()'s launch does with the first card's cached experts, on this card: the rows' inputs quantized,
// gate and up, the activation, its quantization, down, then each output times its weight into its token's row.
void ExpertCard::start(const Layer& L, int il, const float* x, int m, const Job* jobs, int n, float limit, bool gelu,
                       float situ_beta, float situ_lb, float* dst_rows, void* bell, uint32_t seq) {
    if (m < 1 || m > kCpuRows)
        throw std::invalid_argument("--expert-gpu: row count " + std::to_string(m) + " outside 1.." +
                                    std::to_string(kCpuRows));
    OnDevice on(device_);
    if (pending_) {   // a call that ended in an exception (the CPU's experts) left its work: it is dropped
        ck(cudaStreamSynchronize((cudaStream_t) stream_), "--expert-gpu experts");
        pending_ = 0;
    }
    cudaStream_t st = (cudaStream_t) stream_;
    const bool su = L.single_up;
    const size_t in_row = (size_t) (su ? L.exp_in_width(n_embd_) : n_embd_);
    const size_t row = (size_t) (su ? L.exp_out_width(n_embd_) : n_embd_), ff = (size_t) n_ff_;
    const size_t xq_row = kernels::native_q8_1_bytes((int) in_row), q8_row = kernels::native_q8_1_bytes(n_ff_);
    ck(cudaMemcpyAsync(xf_, x, (size_t) m * in_row * sizeof(float), cudaMemcpyHostToDevice, st), "--expert-gpu input");
    ck(cudaMemsetAsync(acc_, 0, (size_t) m * row * sizeof(float), st), "--expert-gpu input");
    kernels::native_quantize_q8_1(xf_, xq_, (int) in_row, m, st);
    const int per = kernels::native_mmvq_slots_wide() ? kSlots : 8;
    const int gu_rows = L.mixed() ? n_ff_ : 2 * n_ff_;
    ScaledRows sum{};
    for (int i0 = 0, k; i0 < n; i0 += k) {
        k = std::min({per, n - i0, kSumRows - i0 % kSumRows});
        kernels::MmvqSlots gate_up{}, up{}, down{};
        if (su) {
            for (int j = 0; j < k; ++j) {
                const Job& c = jobs[i0 + j];
                up.w[j] = c.slot;
                up.x[j] = (const uint8_t*) xq_ + (size_t) c.row * xq_row;
                up.y[j] = g_ + (size_t) j * ff;
                down.w[j] = c.slot + L.gu2();
                down.x[j] = (const uint8_t*) q8_ + (size_t) j * q8_row;
                down.y[j] = d_ + (size_t) ((i0 + j) % kSumRows) * row;
            }
            if (!(k > 1 && kernels::native_mmvq_slots((int) L.gu_type, up, k, (int) in_row, (int) ff, st)))
                for (int j = 0; j < k; ++j)
                    kernels::native_mmvq((int) L.gu_type, up.w[j], up.x[j], up.y[j], (int) in_row, (int) ff, 1, st);
            relu2_clamp_rows(g_, h_, n_ff_, k, L.relu_clamp, st);
            kernels::native_quantize_q8_1(h_, q8_, n_ff_, k, st);
            if (!(k > 1 && kernels::native_mmvq_slots((int) L.d_type, down, k, n_ff_, (int) row, st)))
                for (int j = 0; j < k; ++j)
                    kernels::native_mmvq((int) L.d_type, down.w[j], down.x[j], down.y[j], n_ff_, (int) row, 1, st);
        } else {
            for (int j = 0; j < k; ++j) {
                const Job& c = jobs[i0 + j];
                gate_up.w[j] = c.slot;
                gate_up.x[j] = (const uint8_t*) xq_ + (size_t) c.row * xq_row;
                gate_up.y[j] = g_ + (size_t) j * 2 * ff;
                up.w[j] = c.slot + L.gu_bytes;
                up.x[j] = gate_up.x[j];
                up.y[j] = gate_up.y[j] + ff;
                down.w[j] = c.slot + L.gu2();
                down.x[j] = (const uint8_t*) q8_ + (size_t) j * q8_row;
                down.y[j] = d_ + (size_t) ((i0 + j) % kSumRows) * row;
            }
            if (!(k > 1 && kernels::native_mmvq_slots((int) L.gu_type, gate_up, k, n_embd_, gu_rows, st)))
                for (int j = 0; j < k; ++j)
                    kernels::native_mmvq((int) L.gu_type, gate_up.w[j], gate_up.x[j], gate_up.y[j], n_embd_, gu_rows, 1, st);
            if (L.mixed() && !(k > 1 && kernels::native_mmvq_slots((int) L.u_type, up, k, n_embd_, n_ff_, st)))
                for (int j = 0; j < k; ++j)
                    kernels::native_mmvq((int) L.u_type, up.w[j], up.x[j], up.y[j], n_embd_, n_ff_, 1, st);
            ExpertScales es;
            es.gate = s_gate_[(size_t) il];
            es.up = s_up_[(size_t) il];
            for (int j = 0; j < k && (es.gate || es.up); ++j) es.e[j] = jobs[i0 + j].e;
            const ExpertScales* esp = es.gate || es.up ? &es : nullptr;
            if (situ_beta > 0) situ_rows(g_, h_, n_ff_, k, situ_beta, situ_lb, st, nullptr, esp);
            else if (gelu) geglu_rows(g_, h_, n_ff_, k, st, esp);
            else swiglu_clamp_rows(g_, h_, n_ff_, k, limit, st, esp);
            kernels::native_quantize_q8_1(h_, q8_, n_ff_, k, st);
            if (!(k > 1 && kernels::native_mmvq_slots((int) L.d_type, down, k, n_ff_, n_embd_, st)))
                for (int j = 0; j < k; ++j)
                    kernels::native_mmvq((int) L.d_type, down.w[j], down.x[j], down.y[j], n_ff_, n_embd_, 1, st);
        }
        for (int j = 0; j < k; ++j) {
            const Job& c = jobs[i0 + j];
            const int q = (i0 + j) % kSumRows;
            sum.x[q] = down.y[j];
            sum.acc[q] = acc_ + (size_t) c.row * row;
            sum.w[q] = c.w;
            if (q == kSumRows - 1 || i0 + j == n - 1) add_scaled(sum, q + 1, (int) row, st);
        }
    }
    pending_cols_ = (int) row;
    if (dst_rows) {
        ck(cudaMemcpyAsync(dst_rows, acc_, (size_t) m * row * sizeof(float), cudaMemcpyDeviceToHost, st),
           "--expert-gpu output");
        if (bell) bell_ack((ExpertBell*) bell, seq, st);
        pending_ = 0;
    } else {
        ck(cudaMemcpyAsync(out_, acc_, (size_t) m * row * sizeof(float), cudaMemcpyDeviceToHost, st),
           "--expert-gpu output");
        pending_ = m;
    }
}

void ExpertCard::sync() {
    OnDevice on(device_);
    if (stream_) cudaStreamSynchronize((cudaStream_t) stream_);
    pending_ = 0;
}

void ExpertCard::record_event(void*& ev) {
    if (!stream_) return;
    OnDevice on(device_);
    if (!ev) {
        cudaEvent_t e = nullptr;
        ck(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "--expert-gpu event");
        ev = e;
    }
    ck(cudaEventRecord((cudaEvent_t) ev, (cudaStream_t) stream_), "--expert-gpu event");
}

void ExpertCard::record_batch_done(void*& ev) {
    if (!cp_d_) return;
    OnDevice on(device_);
    if (!ev) {
        cudaEvent_t e = nullptr;
        ck(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "--expert-gpu event");
        ev = e;
    }
    ck(cudaEventRecord((cudaEvent_t) ev, (cudaStream_t) cp_d_), "--expert-gpu event");
}

void ExpertCard::finish_into(float* rows) {
    if (!pending_) return;
    {
        OnDevice on(device_);
        ck(cudaStreamSynchronize((cudaStream_t) stream_), "--expert-gpu experts");
    }
    const size_t count = (size_t) pending_ * (size_t) (pending_cols_ > 0 ? pending_cols_ : n_embd_);
    pending_ = 0;
    for (size_t i = 0; i < count; ++i) rows[i] += out_[i];
}

// The experts the first card's cache did not take go to the second one, in the order the cache chose its own: the
// most used for their bytes first.  ponytail: placed once at load; a later resize of the first card's cache
// (resize_cache()) leaves these where they are, so an expert may then be on both cards (the first one's is used) or
// on neither (the CPU's).  Following the cache would move experts between the cards while it serves.
void Engine::fill_expert_card() {
    if (opt_.expert_gpu < 0 || n_moe_ == 0) return;
    int here = 0, cards = 0;
    ck(cudaGetDevice(&here), "--expert-gpu");
    ck(cudaGetDeviceCount(&cards), "--expert-gpu");
    if (opt_.expert_gpu >= cards || opt_.expert_gpu == here)
        throw std::runtime_error("--expert-gpu " + std::to_string(opt_.expert_gpu) + ": this process sees " +
                                 std::to_string(cards) + " CUDA device(s) and runs the model on device " +
                                 std::to_string(here) + "; name another one");
    ecard_ = std::make_unique<ExpertCard>(opt_.expert_gpu, n_layer_, n_expert_, n_embd_, n_ff_exp_);
    struct Cand {
        int il, e;
        size_t bytes;
        double value;
    };
    std::vector<Cand> cands;
    size_t lacked = 0;
    for (int il = 0; il < (int) layers_.size(); ++il) {
        Layer& L = layers_[(size_t) il];
        if (!L.moe || !kernels::native_mmvq_supported((int) L.gu_type) ||
            !kernels::native_mmvq_supported((int) L.u_type) || !kernels::native_mmvq_supported((int) L.d_type))
            continue;
        // a slot as fill_expert_cache() sizes it: whole blocks of each type, 16-byte aligned, and the zero tail
        const size_t unit = std::lcm(std::lcm(std::lcm(type_block_bytes(L.gu_type), type_block_bytes(L.u_type)),
                                              type_block_bytes(L.d_type)),
                                     size_t(16));
        const size_t bytes = (L.gu2() + L.d_bytes + kTail + unit - 1) / unit * unit;
        for (int e = 0; e < n_expert_; ++e) {
            if (L.slot[(size_t) e]) continue;
            const size_t i = (size_t) il * n_expert_ + e;
            const double used = (double) ((prior_.empty() ? 0 : prior_[i]) + use_[i]);
            cands.push_back({il, e, bytes, used / (double) bytes});
            lacked += bytes;
        }
    }
    std::stable_sort(cands.begin(), cands.end(),
                     [](const Cand& a, const Cand& b) { return a.value != b.value ? a.value > b.value : a.e < b.e; });
    const int reserve = opt_.expert_gpu_reserve_mib >= 0 ? opt_.expert_gpu_reserve_mib : 512;
    ecard_->claim(reserve, lacked);
    for (const Cand& c : cands) ecard_->put(layers_[(size_t) c.il], c.il, c.e, c.bytes);   // a smaller one may still fit
    for (int il = 0; il < (int) layers_.size(); ++il) {
        const Layer& L = layers_[(size_t) il];
        if (L.moe && (!L.h_s_gate.empty() || !L.h_s_up.empty())) ecard_->scales(il, L.h_s_gate, L.h_s_up);
    }
    ecard_->build_prompt_index();
    std::fprintf(stderr,
                 "strata-poly: --expert-gpu %d: %d of the %zu routed experts the first card does not hold are on it "
                 "(%zu MiB, %d MiB left free)\n",
                 opt_.expert_gpu, ecard_->held(), cands.size(), ecard_->used() >> 20, reserve);
}

}  // namespace strata::poly

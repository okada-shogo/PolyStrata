// src/poly/expert_card.hpp - a second CUDA card for the routed experts the first one has no room for (--expert-gpu).
//
// The idea is the Strata project's two-card Inkling 2 engine (engine/src/inkling2/ep_dual_gpu.cu at v0.2.19, MIT):
// each routed expert has one card that owns it, the host routes, hands every card the rows of the tokens that chose its
// experts and adds up what comes back.  Here the first card keeps its expert cache as it is; the second one holds, at
// load, the experts the cache did not take, the most used first, as many as its VRAM has room for.  A call of a few
// tokens (Engine::moe()) gives this card the experts it holds and the CPU the ones neither card has; this card's sums
// are added to the CPU's rows before they go to the first card (Engine::moe_add()).  A prompt batch (moe_rows())
// stays on the first card, which stages what it lacks, as without this card.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::poly {

struct Layer;

class ExpertCard {
public:
    /// A routed expert of one token: its slot on this card (gate | up | down, as Layer::slot), its weight, the token's
    /// row among the call's rows, the expert.
    struct Job {
        const uint8_t* slot;
        float w;
        int row;
        int e;
    };

    /// device: the CUDA device (this process's number) the experts go to.  It is made current only inside the calls
    /// below, which leave the caller's device current again.
    ExpertCard(int device, int n_layer, int n_expert, int n_embd, int n_ff);
    ~ExpertCard();
    ExpertCard(const ExpertCard&) = delete;
    ExpertCard& operator=(const ExpertCard&) = delete;

    int device() const { return device_; }
    /// Claims the VRAM the experts may take: what the card has free less reserve_mib, and no more than `most`
    /// bytes.  Called once, before put().
    size_t claim(int reserve_mib, size_t most);
    /// Copies expert e of layer il into the next slot_bytes of the claim (false: no room left) and keeps it there.
    bool put(const Layer& L, int il, int e, size_t slot_bytes);
    /// Layer il's NVFP4 global scales of gate and up, one an expert, as Layer::h_s_gate and h_s_up (empty: none).
    void scales(int il, const std::vector<float>& gate, const std::vector<float>& up);
    /// Expert e of layer il on this card, or null.
    const uint8_t* slot(int il, int e) const {
        return slots_.empty() ? nullptr : slots_[(size_t) il * (size_t) n_expert_ + (size_t) e];
    }
    int held() const { return held_; }
    size_t used() const { return used_; }

    /// Single-up prompt split: the experts this card holds for layer il, ascending, as the offset table built by
    /// build_prompt_index().  prompt_count(il) counts them (0 when none or no scratch is allocated).
    int prompt_e0(int il) const { return il >= 0 && il < (int) p_e0_.size() ? p_e0_[(size_t) il] : 0; }
    int prompt_count(int il) const { return il >= 0 && il < (int) p_cnt_.size() ? p_cnt_[(size_t) il] : 0; }
    const std::vector<int>& prompt_ids(int il) const {
        static const std::vector<int> none;
        return il >= 0 && il < (int) p_ids_.size() ? p_ids_[(size_t) il] : none;
    }
    /// The event recorded on this card's stream when a prompt_start() chunk has finished its work and copied its
    /// down rows to the host buffer (created on this card, waited on by the first card's stream).
    void* prompt_done_event() const { return prompt_done_ev_; }
    /// Called once after fill_expert_card()'s puts (fills the per-layer contiguous range and offset tables).
    void build_prompt_index();
    /// Allocates this card's prompt scratch for chunks of up to max_tokens tokens / max_rows total expert rows.
    bool prompt_ensure(int max_rows, int max_tokens, int ein, int eout, int nff);
    /// Runs one chunk's ecard-held experts on this card's stream: waits ready_ev (recorded on the first card after
    /// its xq_up copy reached the mapped host buffer), copies xq_up and the metadata, runs up -> relu^2 clamp ->
    /// quantize -> down, sums ecard rows [0, R_e) per token into partial_host [m][eout] (tok_use/tok_w identify the
    /// ecard rows), records prompt_done_event.
    bool prompt_start(const Layer& L, int il, int m, int k_e, int R_e, int max_rows_e, const void* xq_up_host,
                      size_t xq_up_bytes, const int32_t* bounds_host, const int32_t* from_host,
                      const int32_t* tok_use_host, const float* tok_w_host, int used, void* ready_ev,
                      float* partial_host, const int64_t* at_host = nullptr, int n_buckets = 0,
                      const int* b_e0 = nullptr, const int* b_nm = nullptr, const int* b_max_rows = nullptr);
    /// Host arena byte offset of the ei-th held expert of layer il (ascending expert ids), or -1.
    int64_t prompt_at_host(int il, int ei) const {
        return il >= 0 && il < (int) p_at_host_.size() && ei >= 0 && ei < (int) p_at_host_[(size_t) il].size()
                   ? p_at_host_[(size_t) il][(size_t) ei]
                   : -1;
    }

    /// Starts n jobs of layer il for m rows: x is the rows' expert input (n_embd floats a row, pinned host memory, as
    /// the CPU's experts read it).  The activation is the layer's: SiTU when situ_beta > 0, else GELU when gelu, else
    /// SwiGLU clamped at limit.  When dst_rows is non-null, copies acc_ directly to dst_rows on stream_ and, if bell
    /// is non-null, signals bell->ack = seq from the GPU stream (no finish_into() needed).  Otherwise finish_into() waits.
    void start(const Layer& L, int il, const float* x, int m, const Job* jobs, int n, float limit, bool gelu,
               float situ_beta, float situ_lb, float* dst_rows = nullptr, void* bell = nullptr, uint32_t seq = 0);
    /// Waits for start()'s work and adds its sums to `rows` (m rows of n_embd floats, host memory).
    void finish_into(float* rows);
    /// Synchronizes stream_ without touching output rows (used during doorbell unwind).
    void sync();
    /// Records `ev` (an event on this process's device) on this card's stream after the work launched so far.
    void record_event(void*& ev);
    /// Records `ev` after the bucketed prompt_start() chunks' D2H copies (the copy-out stream).
    void record_batch_done(void*& ev);

private:
    int device_ = 0, n_layer_ = 0, n_expert_ = 0, n_embd_ = 0, n_ff_ = 0;
    std::vector<uint8_t*> slots_;      ///< per (layer, expert): its slot here, or null
    std::vector<float*> s_gate_, s_up_;   ///< per layer: the NVFP4 scales here, or null
    uint8_t* arena_ = nullptr;
    size_t arena_bytes_ = 0, used_ = 0;
    int held_ = 0;
    void* stream_ = nullptr;
    // scratch: the rows' inputs, as floats and quantized; gate|up, the activation and its quantization, and down's
    // output of kSlots experts at a time; the rows' sums here and on the host
    float *xf_ = nullptr, *g_ = nullptr, *h_ = nullptr, *d_ = nullptr, *acc_ = nullptr, *out_ = nullptr;
    void *xq_ = nullptr, *q8_ = nullptr;
    int pending_ = 0;   ///< the rows of the call under way; 0: none
    int pending_cols_ = 0;   ///< values a pending row has (n_embd_, or the model's single-up latent width)

    // Single-up prompt scratch on this card and per-layer offset tables (filled once after fill_expert_card()).
    std::vector<int> p_e0_, p_cnt_;
    std::vector<std::vector<int>> p_ids_;
    std::vector<int64_t*> p_at_;
    std::vector<std::vector<int64_t>> p_at_host_;
    void* p_at_chunk_ = nullptr;
    size_t p_at_cap_ = 0;
    void *p_xq_up_ = nullptr, *p_up_out_ = nullptr, *p_xq_down_ = nullptr, *p_down_out_ = nullptr;
    void *p_bounds_ = nullptr, *p_from_ = nullptr, *p_tok_use_ = nullptr, *p_tok_w_ = nullptr;
    // Bucketed prompt_start: two input buffers and two partial-sum buffers, so H2D, compute and the D2H copy of the
    // partial sums pipeline across chunks on their own streams.
    void* p_xq_up2_[2] = {};
    void* p_bounds2_[2] = {};
    void* p_from2_[2] = {};
    void* p_tok_use2_[2] = {};
    void* p_tok_w2_[2] = {};
    void* p_at_chunk2_[2] = {};
    void* p_partial2_[2] = {};
    void* cp_h2d_ = nullptr;
    void* cp_d_ = nullptr;
    void* in_ev_[2] = {};
    void* comp_ev_[2] = {};
    void* d2h_ev_[2] = {};
    int p_buf_seq_ = 0;
    size_t p_chunk_cap_ = 0;
    size_t p_max_rows_ = 0, p_max_tokens_ = 0;
    int p_ein_ = 0, p_eout_ = 0, p_nff_ = 0;
    bool p_ready_ = false;
    void* prompt_done_ev_ = nullptr;
};

}  // namespace strata::poly

// engine/src/poly/nemochonk.hpp - NemoChonk (llama.cpp architecture "nemochonk"), the 95B-A7B hybrid MoE.
//
// Header validation and inventory live in strata/poly/nemochonk_model.hpp.  This class implements the forward
// pass: static 3-stream hyper-connections, DSA attention with a lightning indexer top-k mask, the gated
// delta-product (GDP) recurrence with 3 householder updates, dense relu^2-clamped FFNs, and the latent MoE
// (512 experts, top 10, single up matrix + relu^2 clamped at 16) with its shared expert.
#pragma once

#include "engine.hpp"
#include "strata/poly/nemochonk_kernels.hpp"
#include "strata/poly/nemochonk_model.hpp"

#include <vector>

namespace strata::poly {

class Nemochonk final : public Engine {
public:
    size_t card_row_bytes() const override;
    void save_card_rows(int64_t first, int64_t n, uint8_t* dst) override;
    void load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) override;

    const NemochonkConfig& config() const { return config_; }

protected:
    void load_geometry() override;
    void load_layer(int il) override;
    void prepare_lm_head() override;
    void begin_pass() override;
    size_t recurrent_floats() const override;
    void alloc_caches() override;
    void assign_scratch() override;
    float* prompt_moe_workspace(size_t* floats) override;
    int widest() const override;
    int streams() const override { return hyper_ > 0 ? hyper_ : 1; }
    void layer_head(Layer& L, int il, int n) override;
    void layer_tail(Layer& L, int il, int n) override;
    void output_rows(int first, int rows, float* h) override;
    void route(int il, const float* logits, int32_t token, int* ids, float* w, float* tmp) const override;
    void router_scores(const Layer& L, int n) override;
    void moe_shared(const Layer& L, int il, int n) override;
    void save_layer(int il, int64_t pos, uint8_t* dst) override;
    bool can_record(int n) const override { (void) n; return false; }
    bool layer_records() const override { return false; }
    bool shared_recorded() const override { return false; }
    // The two halves of a window would share this class's per-token buffers (shared_out_, layer_in_, ...), which
    // shift_rows() does not move.
    bool window_halves() const override { return false; }

private:
    struct Block {
        bool attention = false;
        bool has_ffn = false;
        bool is_moe = false;
        // hyper-connection vectors and 3x3 mix (static, read/write converted at conversion time)
        Dev hc_attn_read, hc_attn_write, hc_attn_mix;
        Dev hc_ffn_read, hc_ffn_write, hc_ffn_mix;
        Dev hc_moe_read, pre_exp_norm, routed_norm;
        // DSA attention
        Dev wq, wk, wv, wo;
        Dev idx_q_norm_w, idx_q_norm_b, idx_k_norm_w, idx_k_norm_b, idx_q_b, idx_k, idx_proj;
        // GDP recurrence
        Dev gwq, gwk, gwv, gwo, gw_gate, g_alpha, g_beta, g_a, g_dt, g_norm, g_conv_w;
        float* conv_state = nullptr;   ///< into state_: 3 floats per conv channel
        float* rec_state = nullptr;    ///< into state_: heads * 64 * 128 floats
        // dense FFN
        Dev ffn_up, ffn_down;
        // latent MoE matrices
        Dev gate_inp, latent_down, latent_up;
        std::vector<float> probs_b;    ///< exp_probs_b.bias (host)
        // attention caches (fp16, q8_0 or q4_0 rows; see NemoKvFormat)
        uint8_t* k_cache = nullptr;    ///< one row of nemochonk_kv_row_bytes(head_dim_, kv_format_)
        uint8_t* v_cache = nullptr;
        uint8_t* idx_cache = nullptr;  ///< one row of nemochonk_kv_row_bytes(idx_dim_, kv_format_)
    };

    void attention_layer(Block& B, int il, int n);
    void gdp_layer_run(Block& B, int n);

    NemochonkConfig config_;
    std::vector<Block> blocks_;
    Dev hc_head_read_;

    int hyper_ = 0;
    int n_head_ = 0, head_dim_ = 0, q_dim_ = 0, idx_heads_ = 0, idx_dim_ = 0, idx_top_k_ = 0;
    int ssm_groups_ = 0, ssm_state_ = 0, ssm_inner_ = 0, ssm_v_ = 0, ssm_r_ = 3, ssm_channels_ = 0;
    int moe_latent_ = 0;
    bool has_decay_min_ = false;
    float decay_min_ = 0.f, norm_eps_ = 0.f;
    int q_width_ = 0;   ///< ssm_state * ssm_groups
    int sel_stride_ = 0;
    NemoKvFormat kv_format_ = NemoKvFormat::kFp16;

    // device scratch (per token buffers hold rows_ tokens)
    float* shared_x_ = nullptr;
    float* shared_out_ = nullptr;
    float* routed_x_ = nullptr;
    bool router_precomputed_ = false;
    float* layer_in_ = nullptr;
    float* tmp_x_ = nullptr;
    float* q_attn_ = nullptr;
    float* k_attn_ = nullptr;
    float* v_attn_ = nullptr;
    float* attn_o_ = nullptr;
    float* idx_q_ = nullptr;
    float* idx_w_ = nullptr;
    float* idx_k_ = nullptr;
    float* idx_k_normed_ = nullptr;
    float* gdp_q_ = nullptr;
    float* gdp_k_ = nullptr;
    float* gdp_v_ = nullptr;
    float* gdp_alpha_ = nullptr;
    float* gdp_beta_ = nullptr;
    float* gdp_gate_ = nullptr;
    float* gdp_out_ = nullptr;
    float* gdp_qn_ = nullptr;      ///< normalized conv outputs, one row per token
    float* gdp_kn_ = nullptr;
    float* gdp_vn_ = nullptr;
    float* gdp_bw_ = nullptr;      ///< sigmoid(beta) per (row, head, update)
    float* gdp_dec_ = nullptr;     ///< decay per (row, head)
    float* latent_normed_ = nullptr;
    int32_t* sel_ = nullptr;
    int32_t* sel_n_ = nullptr;
    float* idx_score_ = nullptr;
    size_t idx_ws_cap_ = 0;
    float* attn_split_ = nullptr;   ///< partial online-softmax states of the split-key decode attention path
    float* moe_ws_base_ = nullptr;  ///< scratch region free during Engine::moe (single-up prompt activation workspace)
    size_t moe_ws_floats_ = 0;
};

}  // namespace strata::poly

// engine/src/poly/nemochonk.cpp - the NemoChonk scaffolding: metadata/tensor validation and explicit refusal.
//
// Reference: llama.cpp PR #35028 (branch xsn/nemochonk, src/models/nemochonk.cpp and conversion/nemochonk.py).
// The GGUF facts this validates (IQ2_M NemoChonk-Nano-95B-A7B-Preview): 40 layers = 8 DSA attention + 32 gated
// delta-product recurrent, 28 latent-MoE + 4 dense + 8 FFN-less, 512 experts top-10, latent width 768, 3 residual
// streams, 262144-token tekken-num3 vocabulary.  The compute kernels are the next phase; see the plan file.
#include "nemochonk.hpp"

#include "runtime.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace strata::poly {

[[noreturn]] void Nemochonk::unimplemented(const char* what) const {
    throw std::logic_error(std::string("NemoChonk: ") + what + " is not implemented yet");
}

// Called by Engine::open() -> load_layers() before any weight is uploaded.  Validates the whole header (metadata and
// tensor inventory) with the shared header-only parser, then refuses: there is no forward pass yet.
void Nemochonk::load_geometry() {
    NemochonkConfig cfg;
    const std::string err = nemochonk_parse(
        [&](const std::string& key) { return gg_->get(key); },
        [&](const std::string& name) { return gg_->find(name); }, cfg);
    if (!err.empty()) throw std::runtime_error("NemoChonk: " + err);
    config_ = cfg;

    // Keep the shared geometry fields consistent for diagnostics and for the compute path when it lands.
    n_layer_ = cfg.n_layer;
    n_embd_ = cfg.n_embd;
    n_vocab_ = cfg.n_vocab;
    rms_eps_ = cfg.rms_eps;
    n_expert_ = cfg.n_expert;
    n_used_ = cfg.n_used;
    n_ff_exp_ = cfg.n_ff_exp;
    n_ff_shexp_ = cfg.n_ff_exp;
    n_ff_ = cfg.n_ff_dense;

    throw std::runtime_error(
        "NemoChonk (architecture 'nemochonk') is recognised and its header validated (" +
        std::to_string(cfg.n_layer) + " layers: " + std::to_string(cfg.n_attention) + " sparse-attention, " +
        std::to_string(cfg.n_recurrent) + " recurrent; " + std::to_string(cfg.n_moe) + " MoE, " +
        std::to_string(cfg.n_dense) + " dense, " + std::to_string(cfg.n_no_ffn) + " without FFN; " +
        std::to_string(cfg.n_expert) + " experts, " + std::to_string(cfg.n_used) + " used; " +
        std::to_string(cfg.n_tensors_checked) + " tensors), but the strata-poly compute path for this architecture "
        "is not implemented yet: no model weights were loaded and no tokens can be generated");
}

size_t Nemochonk::card_row_bytes() const { return 0; }

void Nemochonk::save_card_rows(int64_t first, int64_t n, uint8_t* dst) {
    (void) first, (void) n, (void) dst;
    unimplemented("save_card_rows");
}

void Nemochonk::load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
    (void) src, (void) from, (void) count, (void) first, (void) n;
    unimplemented("load_card_rows");
}

void Nemochonk::load_layer(int il) {
    (void) il;
    unimplemented("load_layer");
}

size_t Nemochonk::recurrent_floats() const {
    return config_.recurrent_state_floats > 0 ? (size_t) config_.recurrent_state_floats : 0;
}

void Nemochonk::alloc_caches() { unimplemented("alloc_caches"); }

void Nemochonk::assign_scratch() { unimplemented("assign_scratch"); }

int Nemochonk::widest() const {
    const int q_dim = config_.head_dim * config_.n_head;
    return std::max({config_.n_embd, config_.n_ff_dense, config_.n_ff_exp, q_dim, config_.moe_latent});
}

void Nemochonk::layer_head(Layer& L, int il, int n) {
    (void) L, (void) il, (void) n;
    unimplemented("layer_head");
}

void Nemochonk::layer_tail(Layer& L, int il, int n) {
    (void) L, (void) il, (void) n;
    unimplemented("layer_tail");
}

void Nemochonk::output_rows(int first, int rows, float* h) {
    (void) first, (void) rows, (void) h;
    unimplemented("output_rows");
}

void Nemochonk::route(int il, const float* logits, int32_t token, int* ids, float* w, float* tmp) const {
    (void) il, (void) logits, (void) token, (void) ids, (void) w, (void) tmp;
    unimplemented("route");
}

void Nemochonk::moe_shared(const Layer& L, int il, int n) {
    (void) L, (void) il, (void) n;
    unimplemented("moe_shared");
}

void Nemochonk::save_layer(int il, int64_t pos, uint8_t* dst) {
    (void) il, (void) pos, (void) dst;
    unimplemented("save_layer");
}

}  // namespace strata::poly

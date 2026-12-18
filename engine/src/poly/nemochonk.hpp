// engine/src/poly/nemochonk.hpp - NemoChonk (llama.cpp architecture "nemochonk"), the 95B-A7B hybrid MoE.
//
// First-pass scaffolding: the metadata and tensor inventory are recognised and validated by
// strata/poly/nemochonk_model.hpp, and Engine::open() dispatches "nemochonk" here.  The forward pass (gated
// delta-product recurrence, DSA lightning indexer top-k mask, hyper-connection streams, latent MoE with relu^2)
// is not implemented yet; load_geometry() throws a clear error after validation, so no weights are uploaded and no
// tokens can be generated until the compute path lands.
#pragma once

#include "engine.hpp"
#include "strata/poly/nemochonk_model.hpp"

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
    size_t recurrent_floats() const override;
    void alloc_caches() override;
    void assign_scratch() override;
    int widest() const override;
    int streams() const override { return config_.hyper_count > 0 ? config_.hyper_count : 1; }
    void layer_head(Layer& L, int il, int n) override;
    void layer_tail(Layer& L, int il, int n) override;
    void output_rows(int first, int rows, float* h) override;
    void route(int il, const float* logits, int32_t token, int* ids, float* w, float* tmp) const override;
    void moe_shared(const Layer& L, int il, int n) override;
    void save_layer(int il, int64_t pos, uint8_t* dst) override;

private:
    [[noreturn]] void unimplemented(const char* what) const;

    NemochonkConfig config_;
};

}  // namespace strata::poly

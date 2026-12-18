// engine/include/strata/poly/nemochonk_model.hpp - what a NemoChonk GGUF says of itself, checked from its header.
//
// Header-only and GPU-free: the architecture guard, the metadata fields and the tensor inventory are shared by the
// strata-poly engine (src/poly/nemochonk.cpp) and a host-side test (engine/tests/core/nemochonk_model_test.cpp).
// The reference is llama.cpp's src/models/nemochonk.cpp (PR #35028 branch xsn/nemochonk) and conversion/nemochonk.py.
//
// The architecture string is "nemochonk".  Its layers mix:
//   * gated delta-product recurrence (head_count_kv[i] == 0): attn_q/k/v, attn_output, attn_gate, ssm_* tensors;
//   * sparse DSA attention (head_count_kv[i] == 1): attn_q/k/v/output and an indexer.* block, no RoPE;
//   * per-layer hyper-connections (3 residual streams, static read/write/mix weights already converted from logits);
//   * FFNs that are dense (feed_forward_length[i] > 0, one up matrix + relu^2-clamped-16 + down), latent MoE
//     (expert_feed_forward_length[i] > 0: latent_down -> 512 experts from a latent width -> latent_up + shared
//     expert), or absent (both lengths 0).
#pragma once

#include "strata/artifact/gguf_reader.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <string>
#include <vector>

namespace strata::poly {

struct NemochonkLayer {
    bool attention = false;   ///< head_count_kv == 1 (DSA attention + indexer); false: gated delta-product recurrence
    int n_ff_dense = 0;       ///< feed_forward_length (0 on MoE and FFN-less layers)
    int n_ff_exp = 0;         ///< expert_feed_forward_length (0 on dense and FFN-less layers)
    uint32_t up_expert_type = 0;    ///< ggml type of ffn_up_exps.weight (0 on non-MoE layers)
    uint32_t down_expert_type = 0;  ///< ggml type of ffn_down_exps.weight (0 on non-MoE layers)
};

struct NemochonkConfig {
    int n_layer = 0, n_embd = 0, n_vocab = 0, n_ctx = 0;
    int n_head = 0, head_dim = 0;
    float rms_eps = 0.f, norm_eps = 0.f, rope_freq_base = 0.f;
    int idx_heads = 0, idx_dim = 0, idx_top_k = 0;
    int ssm_conv = 0, ssm_state = 0, ssm_groups = 0, ssm_inner = 0, ssm_dt_rank = 0;
    int ssm_householder = 3;
    bool has_ssm_decay_min = false;
    float ssm_decay_min = 0.f;
    float relu_clamp = 16.f;
    int hyper_count = 0;
    int n_expert = 0, n_used = 0, n_shared = 0, moe_latent = 0;
    float expert_weights_scale = 0.f;
    bool expert_weights_norm = false;
    int expert_gating_func = 0;
    bool router_bias_on_logits = false;
    int n_ff_dense = 0, n_ff_exp = 0;
    std::string tokenizer_pre, tokenizer_model;
    std::vector<NemochonkLayer> layers;
    int n_attention = 0, n_recurrent = 0, n_moe = 0, n_dense = 0, n_no_ffn = 0;
    int n_tensors_checked = 0;
    /// (d_conv - 1) conv taps + h*d*d delta-product state, in floats, for the recurrent layers.
    int64_t recurrent_state_floats = 0;

    int ssm_channels() const {
        const int v_head = ssm_groups > 0 ? ssm_inner / ssm_groups : 0;
        return ssm_groups * (ssm_state + ssm_householder * (ssm_state + v_head));
    }
};

namespace nemochonk_detail {

inline std::string shape_str(const TensorInfo& t) {
    std::string s = "[";
    for (size_t i = 0; i < t.shape.size(); ++i) s += (i ? ", " : "") + std::to_string(t.shape[i]);
    return s + "] " + t.type_name();
}

inline std::string want_str(std::initializer_list<int64_t> dims) {
    std::string s = "[";
    bool first = true;
    for (int64_t d : dims) {
        if (!first) s += ", ";
        first = false;
        s += std::to_string(d);
    }
    return s + "]";
}

inline bool shape_matches(const TensorInfo& t, std::initializer_list<int64_t> want) {
    if (t.shape.size() < want.size()) return false;
    size_t i = 0;
    for (int64_t d : want) {
        if (d < 0 || t.shape[i++] != (uint64_t) d) return false;
    }
    for (; i < t.shape.size(); ++i)
        if (t.shape[i] != 1) return false;
    return true;
}

/// A scalar, or the i-th value of an array.  Arrays of numbers keep their values (the GGUF reader keeps up to 1024).
inline bool layer_value(const MetaValue& v, int i, double& out) {
    if (v.type == MetaType::ARRAY) {
        if (i < 0 || (size_t) i >= v.items.size()) return false;
        if (!v.items[(size_t) i].is_num()) return false;
        out = v.items[(size_t) i].num();
        return true;
    }
    if (!v.is_num()) return false;
    out = v.num();
    return true;
}

}  // namespace nemochonk_detail

/// Parses and validates a NemoChonk model's metadata and tensor inventory.  `meta(key)` returns a MetaValue* (or
/// null) and `tensor(name)` a TensorInfo* (or null).  Returns "" and fills `out` on success, or the first problem.
template <class MetaFn, class TensorFn>
inline std::string nemochonk_parse(const MetaFn& meta, const TensorFn& tensor, NemochonkConfig& out) {
    using namespace nemochonk_detail;
    out = NemochonkConfig{};
    std::string err;

    const MetaValue* arch = meta("general.architecture");
    if (!arch || arch->type != MetaType::STRING) return "missing general.architecture";
    if (arch->s != "nemochonk") return "architecture is '" + arch->s + "', expected 'nemochonk'";

    auto M = [&](const char* key) -> const MetaValue* { return meta(std::string("nemochonk.") + key); };
    auto fail = [&](std::string msg) { if (err.empty()) err = std::move(msg); };

    auto req_num = [&](const char* key, double& v) -> bool {
        const MetaValue* p = M(key);
        if (!p || !p->is_num()) {
            fail(std::string("missing or non-numeric nemochonk.") + key);
            return false;
        }
        v = p->num();
        return true;
    };
    auto req_int = [&](const char* key, int& v) -> bool {
        double d = 0;
        if (!req_num(key, d)) return false;
        if (!(d >= (double) std::numeric_limits<int>::min() && d <= (double) std::numeric_limits<int>::max()) ||
            d != std::floor(d)) {
            fail(std::string("nemochonk.") + key + " is not an integer");
            return false;
        }
        v = (int) d;
        return true;
    };
    auto read_layers = [&](const char* key, bool required, bool& present, std::vector<double>& vals) -> bool {
        const MetaValue* p = M(key);
        present = p != nullptr;
        if (!p) {
            if (required) fail(std::string("missing nemochonk.") + key);
            return !required;
        }
        vals.assign((size_t) out.n_layer, 0.0);
        if (p->type == MetaType::ARRAY) {
            if (p->elem == MetaType::STRING || p->elem == MetaType::ARRAY) {
                fail(std::string("nemochonk.") + key + " is not a numeric array");
                return false;
            }
            if ((int) p->items.size() < out.n_layer) {
                fail(std::string("nemochonk.") + key + " has fewer values than block_count");
                return false;
            }
            for (int i = 0; i < out.n_layer; ++i) {
                if (!p->items[(size_t) i].is_num()) {
                    fail(std::string("nemochonk.") + key + " has a non-numeric entry");
                    return false;
                }
                vals[(size_t) i] = p->items[(size_t) i].num();
            }
            return true;
        }
        if (!p->is_num()) {
            fail(std::string("nemochonk.") + key + " is not numeric");
            return false;
        }
        std::fill(vals.begin(), vals.end(), p->num());
        return true;
    };

    if (!req_int("block_count", out.n_layer)) return err;
    if (out.n_layer <= 0 || out.n_layer > 1024) return "unsupported NemoChonk: block_count is out of range";
    if (const MetaValue* nx = M("nextn_predict_layers")) {
        if (!nx->is_num() || nx->u != 0)
            return "NemoChonk MTP/draft layer(s) (nemochonk.nextn_predict_layers) are not supported yet";
    }
    if (!req_int("embedding_length", out.n_embd)) return err;
    if (out.n_embd <= 0 || out.n_embd % 32 != 0) return "unsupported NemoChonk: bad embedding_length";
    if (!req_int("vocab_size", out.n_vocab)) return err;
    if (out.n_vocab <= 0) return "unsupported NemoChonk: bad vocab_size";
    int n_ctx = 0;
    if (M("context_length") && req_int("context_length", n_ctx)) out.n_ctx = n_ctx;

    // attention geometry: head_count (scalar or per-layer), head_count_kv (0 = recurrence, 1 = sparse attention)
    {
        bool present = false;
        std::vector<double> heads, kv;
        if (!read_layers("attention.head_count", true, present, heads)) return err;
        if (!read_layers("attention.head_count_kv", true, present, kv)) return err;
        for (int i = 0; i < out.n_layer; ++i) {
            if (!(heads[(size_t) i] > 0 && heads[(size_t) i] == std::floor(heads[(size_t) i])) || heads[(size_t) i] > 256)
                return "unsupported NemoChonk: bad attention.head_count in layer " + std::to_string(i);
            if (i == 0) out.n_head = (int) heads[0];
            else if ((int) heads[(size_t) i] != out.n_head)
                return "unsupported NemoChonk: attention.head_count differs by layer";
            if (kv[(size_t) i] != 0 && kv[(size_t) i] != 1)
                return "unsupported NemoChonk: attention.head_count_kv must be 0 or 1 in layer " + std::to_string(i);
        }
    }
    if (!req_int("attention.key_length", out.head_dim)) return err;
    int value_length = 0;
    if (!req_int("attention.value_length", value_length)) return err;
    if (out.head_dim <= 0 || out.head_dim != value_length)
        return "unsupported NemoChonk: bad attention key/value length";
    {
        double v = 0;
        if (!req_num("attention.layer_norm_rms_epsilon", v) || !(v > 0))
            return "unsupported NemoChonk: bad attention.layer_norm_rms_epsilon";
        out.rms_eps = (float) v;
        if (!req_num("attention.layer_norm_epsilon", v) || !(v > 0))
            return "unsupported NemoChonk: bad attention.layer_norm_epsilon";
        out.norm_eps = (float) v;
    }
    if (const MetaValue* rope = M("rope.freq_base")) {
        if (rope->is_num() && rope->num() > 0) out.rope_freq_base = (float) rope->num();
    }
    if (!req_int("attention.indexer.head_count", out.idx_heads) ||
        !req_int("attention.indexer.key_length", out.idx_dim) ||
        !req_int("attention.indexer.top_k", out.idx_top_k))
        return err;
    if (out.idx_heads <= 0 || out.idx_dim <= 0 || out.idx_top_k <= 0 || out.idx_dim > 2048)
        return "unsupported NemoChonk: bad indexer dimensions";

    // gated delta-product recurrence (GDP)
    if (!req_int("ssm.conv_kernel", out.ssm_conv) || !req_int("ssm.state_size", out.ssm_state) ||
        !req_int("ssm.group_count", out.ssm_groups) || !req_int("ssm.inner_size", out.ssm_inner) ||
        !req_int("ssm.time_step_rank", out.ssm_dt_rank))
        return err;
    if (out.ssm_conv != 4 || out.ssm_state != 128 || out.ssm_groups <= 0 || out.ssm_groups > 256 ||
        out.ssm_dt_rank != out.ssm_groups || out.ssm_inner != 64 * out.ssm_groups)
        return "unsupported NemoChonk: bad ssm dimensions (llama.cpp requires conv 4, state 128, "
               "time_step_rank == group_count, inner == 64 * group_count)";
    if (const MetaValue* dm = M("ssm.decay_min")) {
        if (!dm->is_num()) return "unsupported NemoChonk: bad ssm.decay_min";
        out.has_ssm_decay_min = true;
        out.ssm_decay_min = (float) dm->num();
    }
    if (!req_int("hyper_connection.count", out.hyper_count)) return err;
    if (out.hyper_count != 3) return "unsupported NemoChonk: hyper_connection.count is not 3";

    // MoE routing
    if (!req_int("expert_count", out.n_expert) || !req_int("expert_shared_count", out.n_shared)) return err;
    if (out.n_expert <= 0 || out.n_shared != 1)
        return "unsupported NemoChonk: expert_count must be positive and expert_shared_count 1";
    if (!req_int("expert_gating_func", out.expert_gating_func)) return err;
    if (out.expert_gating_func != 2) return "unsupported NemoChonk: expert_gating_func is not SIGMOID (2)";
    if (!req_int("moe_latent_size", out.moe_latent)) return err;
    if (out.moe_latent <= 0 || out.moe_latent % 32 != 0)
        return "unsupported NemoChonk: bad moe_latent_size";
    {
        double v = 0;
        if (!req_num("expert_weights_scale", v) || !(v > 0)) return "unsupported NemoChonk: bad expert_weights_scale";
        out.expert_weights_scale = (float) v;
        const MetaValue* wn = M("expert_weights_norm");
        if (!wn || !wn->is_num()) return "unsupported NemoChonk: missing expert_weights_norm";
        out.expert_weights_norm = wn->u != 0;
    }
    {
        const MetaValue* bias = M("router_bias_space");
        if (!bias || bias->type != MetaType::STRING)
            return "unsupported NemoChonk: missing nemochonk.router_bias_space";
        if (bias->s != "score" && bias->s != "logit")
            return "unsupported NemoChonk: router_bias_space must be 'score' or 'logit'";
        out.router_bias_on_logits = bias->s == "logit";
    }
    {
        bool present = false;
        std::vector<double> used;
        if (!read_layers("expert_used_count", true, present, used)) return err;
        bool fixed = false;
        int used_val = 0;
        for (int i = 0; i < out.n_layer; ++i) {
            const double u = used[(size_t) i];
            if (!(u >= 1 && u <= std::min(out.n_expert, 32) && u == std::floor(u)))
                return "unsupported NemoChonk: bad expert_used_count in layer " + std::to_string(i);
            if (!fixed) {
                used_val = (int) u;
                fixed = true;
            } else if ((int) u != used_val) {
                return "unsupported NemoChonk: per-layer expert_used_count differs (not supported yet)";
            }
        }
        out.n_used = used_val;
    }

    // per-layer FFN pattern and widths
    std::vector<double> dense_len, exp_len;
    {
        bool present = false;
        if (!read_layers("feed_forward_length", false, present, dense_len)) return err;
        if (!present) dense_len.assign((size_t) out.n_layer, 0.0);
        if (!read_layers("expert_feed_forward_length", false, present, exp_len)) return err;
        if (!present) exp_len.assign((size_t) out.n_layer, 0.0);
    }
    {
        bool present = false;
        std::vector<double> kv;
        if (!read_layers("attention.head_count_kv", true, present, kv)) return err;
        out.layers.assign((size_t) out.n_layer, NemochonkLayer{});
        int dense_w = 0, exp_w = 0;
        for (int i = 0; i < out.n_layer; ++i) {
            NemochonkLayer& L = out.layers[(size_t) i];
            L.attention = kv[(size_t) i] != 0;
            (L.attention ? out.n_attention : out.n_recurrent)++;
            const double df = dense_len[(size_t) i], ef = exp_len[(size_t) i];
            if (df < 0 || ef < 0 || df != std::floor(df) || ef != std::floor(ef))
                return "unsupported NemoChonk: bad FFN width in layer " + std::to_string(i);
            if (df > 0 && ef > 0)
                return "unsupported NemoChonk: layer " + std::to_string(i) + " has both a dense and an expert FFN";
            L.n_ff_dense = (int) df;
            L.n_ff_exp = (int) ef;
            if (ef > 0) {
                if (ef > (double) std::numeric_limits<int>::max())
                    return "unsupported NemoChonk: expert_feed_forward_length is too large";
                if (exp_w == 0) exp_w = (int) ef;
                else if ((int) ef != exp_w)
                    return "unsupported NemoChonk: per-layer expert_feed_forward_length differs (not supported yet)";
                out.n_moe++;
            } else if (df > 0) {
                if (df > (double) std::numeric_limits<int>::max())
                    return "unsupported NemoChonk: feed_forward_length is too large";
                if (dense_w == 0) dense_w = (int) df;
                else if ((int) df != dense_w)
                    return "unsupported NemoChonk: per-layer feed_forward_length differs (not supported yet)";
                out.n_dense++;
            } else {
                out.n_no_ffn++;
            }
        }
        out.n_ff_dense = dense_w;
        out.n_ff_exp = exp_w;
        if (out.n_moe > 0 && out.n_ff_exp <= 0) return "unsupported NemoChonk: bad expert width";
    }

    // tokenizer hints (not required by the engine, checked by the catalog / tests)
    if (const MetaValue* p = meta("tokenizer.ggml.pre"))
        if (p->type == MetaType::STRING) out.tokenizer_pre = p->s;
    if (const MetaValue* p = meta("tokenizer.ggml.model"))
        if (p->type == MetaType::STRING) out.tokenizer_model = p->s;

    // geometry of the recurrent state
    {
        const int64_t channels = out.ssm_channels();
        const int64_t per_layer = (int64_t) (out.ssm_conv - 1) * channels +
                                  (int64_t) out.ssm_groups * out.ssm_state * out.ssm_state;
        out.recurrent_state_floats = per_layer * out.n_recurrent;
    }

    // ---- required tensor inventory (names and shapes from llama.cpp's llama_model_nemochonk::load_arch_tensors) ----
    auto n = [](int64_t v) { return v; };
    auto want = [&](const std::string& name, std::initializer_list<int64_t> dims, uint32_t* type_out = nullptr) -> bool {
        const TensorInfo* t = tensor(name);
        if (!t) {
            fail("missing tensor " + name);
            return false;
        }
        if (!shape_matches(*t, dims)) {
            fail(name + " is " + shape_str(*t) + ", expected " + want_str(dims));
            return false;
        }
        if (tensor_payload_bytes(*t) == 0) {
            fail(name + " is " + shape_str(*t) + ": unsupported type or a row is not whole blocks");
            return false;
        }
        out.n_tensors_checked++;
        if (type_out) *type_out = t->type;
        return true;
    };

    if (!want("token_embd.weight", {out.n_embd, out.n_vocab})) return err;
    if (!want("output.weight", {out.n_embd, out.n_vocab})) return err;
    if (!want("output_norm.weight", {out.n_embd})) return err;
    if (!want("hc_head_read.weight", {out.hyper_count})) return err;

    const int64_t d = (int64_t) out.ssm_state * out.ssm_groups;
    const int64_t r = 3;   // ssm_householder_count, fixed by llama.cpp for NemoChonk
    const int64_t v_head = out.ssm_inner / out.ssm_groups;
    const int64_t channels = out.ssm_channels();
    const int64_t q_dim = (int64_t) out.n_head * out.head_dim;

    for (int il = 0; il < out.n_layer; ++il) {
        const NemochonkLayer& L = out.layers[(size_t) il];
        const std::string b = "blk." + std::to_string(il) + ".";
        if (!want(b + "attn_norm.weight", {out.n_embd})) return err;
        if (!want(b + "hc_attn_read.weight", {out.hyper_count}) ||
            !want(b + "hc_attn_write.weight", {out.hyper_count}) ||
            !want(b + "hc_attn_mix.weight", {out.hyper_count, out.hyper_count}))
            return err;
        if (L.attention) {
            if (!want(b + "attn_q.weight", {out.n_embd, q_dim}) ||
                !want(b + "attn_k.weight", {out.n_embd, out.head_dim}) ||
                !want(b + "attn_v.weight", {out.n_embd, out.head_dim}) ||
                !want(b + "attn_output.weight", {q_dim, out.n_embd}))
                return err;
            if (!want(b + "indexer.q_norm.weight", {out.n_embd}) ||
                !want(b + "indexer.q_norm.bias", {out.n_embd}) ||
                !want(b + "indexer.k_norm.weight", {out.idx_dim}) ||
                !want(b + "indexer.k_norm.bias", {out.idx_dim}) ||
                !want(b + "indexer.attn_q_b.weight", {out.n_embd, (int64_t) out.idx_dim * out.idx_heads}) ||
                !want(b + "indexer.attn_k.weight", {out.n_embd, out.idx_dim}) ||
                !want(b + "indexer.proj.weight", {out.n_embd, out.idx_heads}))
                return err;
        } else {
            if (!want(b + "attn_q.weight", {out.n_embd, d}) ||
                !want(b + "attn_k.weight", {out.n_embd, d * r}) ||
                !want(b + "attn_v.weight", {out.n_embd, (int64_t) out.ssm_inner * r}) ||
                !want(b + "attn_output.weight", {out.ssm_inner, out.n_embd}) ||
                !want(b + "attn_gate.weight", {out.n_embd, out.ssm_inner}) ||
                !want(b + "ssm_conv1d.weight", {out.ssm_conv, channels}) ||
                !want(b + "ssm_alpha.weight", {out.n_embd, out.ssm_groups}) ||
                !want(b + "ssm_beta.weight", {out.n_embd, (int64_t) out.ssm_groups * r}) ||
                !want(b + "ssm_a.weight", {out.ssm_groups}) ||
                !want(b + "ssm_dt.bias", {out.ssm_groups}) ||
                !want(b + "ssm_norm.weight", {out.ssm_inner}))
                return err;
        }
        if (L.n_ff_dense > 0) {
            if (!want(b + "ffn_norm.weight", {out.n_embd}) ||
                !want(b + "hc_ffn_read.weight", {out.hyper_count}) ||
                !want(b + "hc_ffn_write.weight", {out.hyper_count}) ||
                !want(b + "hc_ffn_mix.weight", {out.hyper_count, out.hyper_count}) ||
                !want(b + "ffn_up.weight", {out.n_embd, L.n_ff_dense}) ||
                !want(b + "ffn_down.weight", {L.n_ff_dense, out.n_embd}))
                return err;
            if (tensor(b + "ffn_gate.weight"))
                return "unsupported NemoChonk: dense layer " + std::to_string(il) + " has ffn_gate.weight";
        } else if (L.n_ff_exp > 0) {
            if (!want(b + "ffn_norm.weight", {out.n_embd}) ||
                !want(b + "hc_ffn_read.weight", {out.hyper_count}) ||
                !want(b + "hc_ffn_write.weight", {out.hyper_count}) ||
                !want(b + "hc_ffn_mix.weight", {out.hyper_count, out.hyper_count}) ||
                !want(b + "hc_moe_read.weight", {out.hyper_count}) ||
                !want(b + "ffn_pre_exp_norm.weight", {out.n_embd}) ||
                !want(b + "ffn_gate_inp.weight", {out.n_embd, out.n_expert}) ||
                !want(b + "exp_probs_b.bias", {out.n_expert}) ||
                !want(b + "ffn_latent_down.weight", {out.n_embd, out.moe_latent}) ||
                !want(b + "ffn_latent_up.weight", {out.moe_latent, out.n_embd}) ||
                !want(b + "ffn_routed_norm.weight", {out.moe_latent}))
                return err;
            uint32_t ut = 0, dt = 0;
            if (!want(b + "ffn_up_exps.weight", {out.moe_latent, L.n_ff_exp, out.n_expert}, &ut) ||
                !want(b + "ffn_down_exps.weight", {L.n_ff_exp, out.moe_latent, out.n_expert}, &dt) ||
                !want(b + "ffn_up_shexp.weight", {out.n_embd, L.n_ff_exp}) ||
                !want(b + "ffn_down_shexp.weight", {L.n_ff_exp, out.n_embd}))
                return err;
            out.layers[(size_t) il].up_expert_type = ut;
            out.layers[(size_t) il].down_expert_type = dt;
            if (tensor(b + "ffn_gate_exps.weight") || tensor(b + "ffn_gate_shexp.weight"))
                return "unsupported NemoChonk: MoE layer " + std::to_string(il) +
                       " has a gate expert tensor; NemoChonk uses single up matrices with relu^2";
        } else {
            if (tensor(b + "ffn_norm.weight") || tensor(b + "ffn_up.weight") || tensor(b + "ffn_down.weight"))
                return "unsupported NemoChonk: layer " + std::to_string(il) +
                       " has FFN tensors but both feed-forward lengths are 0";
        }
    }

    return err;
}

/// The same against a single GgufFile (shard 1's header or a whole single-file model).
inline std::string nemochonk_parse(const GgufFile& g, NemochonkConfig& out) {
    return nemochonk_parse([&](const std::string& k) { return g.get(k); },
                           [&](const std::string& n) { return g.find(n); }, out);
}

}  // namespace strata::poly

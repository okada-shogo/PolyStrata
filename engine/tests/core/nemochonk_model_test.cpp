// engine/tests/core/nemochonk_model_test.cpp - NemoChonk metadata and tensor-inventory validation on synthetic
// headers (no GPU, no weights), plus an optional check of a real GGUF header:
//
//   nemochonk_model_test
//   nemochonk_model_test --real /path/to/NemoChonk-...gguf
//
// The parser is header-only (engine/include/strata/poly/nemochonk_model.hpp); the real check mmaps the GGUF and reads
// only its metadata and tensor directory.
#include "strata/poly/nemochonk_model.hpp"

#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

using namespace strata;
using namespace strata::poly;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

MetaValue m_u(uint64_t v) {
    MetaValue m;
    m.type = MetaType::U32;
    m.u = v;
    return m;
}
MetaValue m_f(double v) {
    MetaValue m;
    m.type = MetaType::F32;
    m.f = v;
    return m;
}
MetaValue m_s(const std::string& s) {
    MetaValue m;
    m.type = MetaType::STRING;
    m.s = s;
    return m;
}
MetaValue m_arr(std::initializer_list<double> vals) {
    MetaValue m;
    m.type = MetaType::ARRAY;
    m.elem = MetaType::U32;
    m.count = vals.size();
    for (double x : vals) m.items.push_back(m_f(x));
    return m;
}

struct Model {
    std::map<std::string, MetaValue> meta;
    std::map<std::string, TensorInfo> tensors;
    int expected_tensors = 0;

    void add_meta(const std::string& k, const MetaValue& v) { meta[k] = v; }
    void add_tensor(const std::string& name, std::initializer_list<uint64_t> shape, uint32_t type = 0) {
        TensorInfo t;
        t.name = name;
        t.shape.assign(shape.begin(), shape.end());
        t.type = type;
        tensors[name] = t;
        ++expected_tensors;
    }

    const MetaValue* get(const std::string& k) const {
        auto it = meta.find(k);
        return it == meta.end() ? nullptr : &it->second;
    }
    const TensorInfo* find(const std::string& n) const {
        auto it = tensors.find(n);
        return it == tensors.end() ? nullptr : &it->second;
    }
    std::string parse(NemochonkConfig& cfg) const {
        return nemochonk_parse([&](const std::string& k) { return get(k); },
                               [&](const std::string& n) { return find(n); }, cfg);
    }
};

// 4 layers: 0 = recurrent + dense, 1 = recurrent + no FFN, 2 = sparse attention + MoE, 3 = recurrent + MoE.
Model make_model() {
    Model M;
    const uint64_t n_layer = 4, n_embd = 256, n_vocab = 1024;
    const uint64_t n_head = 8, head_dim = 64;
    const uint64_t idx_heads = 4, idx_dim = 128;
    const uint64_t ssm_groups = 2, ssm_state = 128, ssm_inner = 128, ssm_conv = 4, hyper = 3;
    const uint64_t n_expert = 8, n_used = 2, latent = 64;
    const uint64_t dense_ff = 512, exp_ff = 128;
    const uint64_t d = ssm_state * ssm_groups;                      // attn_q width of recurrent layers
    const uint64_t v_head = ssm_inner / ssm_groups;
    const uint64_t r = 3;
    const uint64_t channels = ssm_groups * (ssm_state + r * (ssm_state + v_head));
    const uint64_t q_dim = n_head * head_dim;

    M.add_meta("general.architecture", m_s("nemochonk"));
    M.add_meta("nemochonk.block_count", m_u(n_layer));
    M.add_meta("nemochonk.embedding_length", m_u(n_embd));
    M.add_meta("nemochonk.vocab_size", m_u(n_vocab));
    M.add_meta("nemochonk.context_length", m_u(4096));
    M.add_meta("nemochonk.attention.head_count", m_u(n_head));
    M.add_meta("nemochonk.attention.head_count_kv", m_arr({0, 0, 1, 0}));
    M.add_meta("nemochonk.attention.key_length", m_u(head_dim));
    M.add_meta("nemochonk.attention.value_length", m_u(head_dim));
    M.add_meta("nemochonk.attention.layer_norm_rms_epsilon", m_f(1e-5));
    M.add_meta("nemochonk.attention.layer_norm_epsilon", m_f(1e-6));
    M.add_meta("nemochonk.rope.freq_base", m_f(10000.0));
    M.add_meta("nemochonk.attention.indexer.head_count", m_u(idx_heads));
    M.add_meta("nemochonk.attention.indexer.key_length", m_u(idx_dim));
    M.add_meta("nemochonk.attention.indexer.top_k", m_u(16));
    M.add_meta("nemochonk.ssm.conv_kernel", m_u(ssm_conv));
    M.add_meta("nemochonk.ssm.state_size", m_u(ssm_state));
    M.add_meta("nemochonk.ssm.group_count", m_u(ssm_groups));
    M.add_meta("nemochonk.ssm.inner_size", m_u(ssm_inner));
    M.add_meta("nemochonk.ssm.time_step_rank", m_u(ssm_groups));
    M.add_meta("nemochonk.hyper_connection.count", m_u(hyper));
    M.add_meta("nemochonk.expert_count", m_u(n_expert));
    M.add_meta("nemochonk.expert_used_count", m_u(n_used));
    M.add_meta("nemochonk.expert_shared_count", m_u(1));
    M.add_meta("nemochonk.expert_gating_func", m_u(2));
    M.add_meta("nemochonk.moe_latent_size", m_u(latent));
    M.add_meta("nemochonk.expert_weights_scale", m_f(3.16));
    M.add_meta("nemochonk.expert_weights_norm", m_u(1));
    M.add_meta("nemochonk.router_bias_space", m_s("score"));
    M.add_meta("nemochonk.feed_forward_length", m_arr({(double) dense_ff, 0, 0, 0}));
    M.add_meta("nemochonk.expert_feed_forward_length", m_arr({0, 0, (double) exp_ff, (double) exp_ff}));
    M.add_meta("tokenizer.ggml.pre", m_s("tekken-num3"));
    M.add_meta("tokenizer.ggml.model", m_s("gpt2"));

    M.add_tensor("token_embd.weight", {n_embd, n_vocab});
    M.add_tensor("output.weight", {n_embd, n_vocab});
    M.add_tensor("output_norm.weight", {n_embd});
    M.add_tensor("hc_head_read.weight", {hyper});

    for (int il = 0; il < 4; ++il) {
        const std::string b = "blk." + std::to_string(il) + ".";
        M.add_tensor(b + "attn_norm.weight", {n_embd});
        M.add_tensor(b + "hc_attn_read.weight", {hyper});
        M.add_tensor(b + "hc_attn_write.weight", {hyper});
        M.add_tensor(b + "hc_attn_mix.weight", {hyper, hyper});
        if (il == 2) {   // attention + indexer
            M.add_tensor(b + "attn_q.weight", {n_embd, q_dim});
            M.add_tensor(b + "attn_k.weight", {n_embd, head_dim});
            M.add_tensor(b + "attn_v.weight", {n_embd, head_dim});
            M.add_tensor(b + "attn_output.weight", {q_dim, n_embd});
            M.add_tensor(b + "indexer.q_norm.weight", {n_embd});
            M.add_tensor(b + "indexer.q_norm.bias", {n_embd});
            M.add_tensor(b + "indexer.k_norm.weight", {idx_dim});
            M.add_tensor(b + "indexer.k_norm.bias", {idx_dim});
            M.add_tensor(b + "indexer.attn_q_b.weight", {n_embd, idx_dim * idx_heads});
            M.add_tensor(b + "indexer.attn_k.weight", {n_embd, idx_dim});
            M.add_tensor(b + "indexer.proj.weight", {n_embd, idx_heads});
        } else {   // gated delta-product recurrence
            M.add_tensor(b + "attn_q.weight", {n_embd, d});
            M.add_tensor(b + "attn_k.weight", {n_embd, d * r});
            M.add_tensor(b + "attn_v.weight", {n_embd, ssm_inner * r});
            M.add_tensor(b + "attn_output.weight", {ssm_inner, n_embd});
            M.add_tensor(b + "attn_gate.weight", {n_embd, ssm_inner});
            M.add_tensor(b + "ssm_conv1d.weight", {ssm_conv, channels, 1, 1});
            M.add_tensor(b + "ssm_alpha.weight", {n_embd, ssm_groups});
            M.add_tensor(b + "ssm_beta.weight", {n_embd, ssm_groups * r});
            M.add_tensor(b + "ssm_a.weight", {ssm_groups});
            M.add_tensor(b + "ssm_dt.bias", {ssm_groups});
            M.add_tensor(b + "ssm_norm.weight", {ssm_inner});
        }
        if (il == 0) {
            M.add_tensor(b + "ffn_norm.weight", {n_embd});
            M.add_tensor(b + "hc_ffn_read.weight", {hyper});
            M.add_tensor(b + "hc_ffn_write.weight", {hyper});
            M.add_tensor(b + "hc_ffn_mix.weight", {hyper, hyper});
            M.add_tensor(b + "ffn_up.weight", {n_embd, dense_ff});
            M.add_tensor(b + "ffn_down.weight", {dense_ff, n_embd});
        } else if (il == 2 || il == 3) {
            M.add_tensor(b + "ffn_norm.weight", {n_embd});
            M.add_tensor(b + "hc_ffn_read.weight", {hyper});
            M.add_tensor(b + "hc_ffn_write.weight", {hyper});
            M.add_tensor(b + "hc_ffn_mix.weight", {hyper, hyper});
            M.add_tensor(b + "hc_moe_read.weight", {hyper});
            M.add_tensor(b + "ffn_pre_exp_norm.weight", {n_embd});
            M.add_tensor(b + "ffn_gate_inp.weight", {n_embd, n_expert});
            M.add_tensor(b + "exp_probs_b.bias", {n_expert});
            M.add_tensor(b + "ffn_latent_down.weight", {n_embd, latent});
            M.add_tensor(b + "ffn_latent_up.weight", {latent, n_embd});
            M.add_tensor(b + "ffn_routed_norm.weight", {latent});
            M.add_tensor(b + "ffn_up_exps.weight", {latent, exp_ff, n_expert, 1});
            M.add_tensor(b + "ffn_down_exps.weight", {exp_ff, latent, n_expert, 1});
            M.add_tensor(b + "ffn_up_shexp.weight", {n_embd, exp_ff});
            M.add_tensor(b + "ffn_down_shexp.weight", {exp_ff, n_embd});
        }
    }
    return M;
}

void test_synthetic() {
    const Model M = make_model();
    NemochonkConfig cfg;
    const std::string err = M.parse(cfg);
    check(err.empty(), "synthetic model parses: " + err);
    if (err.empty()) {
        check(cfg.n_layer == 4 && cfg.n_embd == 256 && cfg.n_vocab == 1024 && cfg.n_ctx == 4096, "geometry");
        check(cfg.n_attention == 1 && cfg.n_recurrent == 3, "layer kinds");
        check(cfg.n_moe == 2 && cfg.n_dense == 1 && cfg.n_no_ffn == 1, "FFN kinds");
        check(cfg.n_tensors_checked == M.expected_tensors, "tensor count");
        check(cfg.n_used == 2 && cfg.n_expert == 8 && cfg.moe_latent == 64, "MoE geometry");
        check(cfg.hyper_count == 3 && cfg.ssm_householder == 3 && cfg.relu_clamp == 16.f, "fixed constants");
        check(cfg.recurrent_state_floats == 3 * ((int64_t) (4 - 1) * 1408 + 2 * 128 * 128), "recurrent state");
        check(cfg.tokenizer_pre == "tekken-num3" && cfg.tokenizer_model == "gpt2", "tokenizer hints");
        check(cfg.layers[2].attention && cfg.layers[2].n_ff_exp == 128 && cfg.layers[0].n_ff_dense == 512,
              "per-layer flags");
    }

    {
        Model B = make_model();
        B.add_meta("general.architecture", m_s("llama"));
        NemochonkConfig c;
        check(B.parse(c).find("architecture") != std::string::npos, "unknown architecture is refused");
    }
    {
        Model B = make_model();
        B.add_meta("nemochonk.attention.head_count_kv", m_arr({0, 2, 1, 0}));
        NemochonkConfig c;
        check(B.parse(c).find("head_count_kv") != std::string::npos, "head_count_kv other than 0/1 is refused");
    }
    {
        Model B = make_model();
        B.tensors.erase("blk.2.ffn_up_exps.weight");
        NemochonkConfig c;
        check(B.parse(c).find("missing tensor blk.2.ffn_up_exps.weight") != std::string::npos,
              "missing expert tensor names the tensor");
    }
    {
        Model B = make_model();
        B.tensors["blk.0.attn_q.weight"].shape = {256, 257};
        NemochonkConfig c;
        const std::string e = B.parse(c);
        check(e.find("blk.0.attn_q.weight") != std::string::npos && e.find("expected") != std::string::npos,
              "bad tensor shape names the tensor");
    }
    {
        Model B = make_model();
        B.add_meta("nemochonk.nextn_predict_layers", m_u(1));
        NemochonkConfig c;
        check(B.parse(c).find("MTP") != std::string::npos, "MTP layers are refused explicitly");
    }
    {
        Model B = make_model();
        B.add_tensor("blk.2.ffn_gate_exps.weight", {64, 128, 8});
        NemochonkConfig c;
        check(B.parse(c).find("gate expert tensor") != std::string::npos, "gate expert tensors are refused");
    }
    {
        Model B = make_model();
        B.add_meta("nemochonk.router_bias_space", m_s("logits"));
        NemochonkConfig c;
        check(B.parse(c).find("router_bias_space") != std::string::npos, "bad router_bias_space is refused");
    }
    {
        Model B = make_model();
        B.add_meta("nemochonk.feed_forward_length", m_arr({512, 0, 256, 0}));
        NemochonkConfig c;
        check(B.parse(c).find("both a dense and an expert FFN") != std::string::npos,
              "a layer with both FFN kinds is refused");
    }
}

void test_real(const char* path) {
    GgufFile g(path);
    NemochonkConfig cfg;
    const std::string err = nemochonk_parse(g, cfg);
    if (!err.empty()) {
        std::fprintf(stderr, "FAIL: real model %s: %s\n", path, err.c_str());
        ++failures;
        return;
    }
    std::printf("nemochonk real: %d layers (%d attention, %d recurrent; %d MoE, %d dense, %d no FFN), "
                "%d experts top %d, latent %d, %d tensors validated, %lld recurrent state floats\n",
                cfg.n_layer, cfg.n_attention, cfg.n_recurrent, cfg.n_moe, cfg.n_dense, cfg.n_no_ffn,
                cfg.n_expert, cfg.n_used, cfg.moe_latent, cfg.n_tensors_checked,
                (long long) cfg.recurrent_state_floats);
    check(cfg.n_layer == 40 && cfg.n_attention == 8 && cfg.n_recurrent == 32, "real: 40 layers = 8 + 32");
    check(cfg.n_moe == 28 && cfg.n_dense == 4 && cfg.n_no_ffn == 8, "real: 28 MoE + 4 dense + 8 FFN-less");
    check(cfg.n_embd == 3072 && cfg.n_head == 16 && cfg.head_dim == 256, "real: 3072 wide, 16 heads of 256");
    check(cfg.n_expert == 512 && cfg.n_used == 10 && cfg.moe_latent == 768 && cfg.n_ff_exp == 4096,
          "real: 512 experts top-10, latent 768, expert FFN 4096");
    check(cfg.ssm_groups == 24 && cfg.ssm_state == 128 && cfg.ssm_inner == 1536 && cfg.ssm_channels() == 16896,
          "real: GDP groups/state/inner");
    check(cfg.idx_heads == 4 && cfg.idx_dim == 128 && cfg.idx_top_k == 2048, "real: indexer");
    check(cfg.hyper_count == 3 && cfg.expert_weights_norm && !cfg.router_bias_on_logits, "real: hyper/routing");
    check(cfg.tokenizer_pre == "tekken-num3" && cfg.tokenizer_model == "gpt2" && cfg.n_vocab == 262144,
          "real: tokenizer");
    check(cfg.n_tensors_checked == 1048, "real: 1048 tensors");
    check(cfg.layers.size() == 40 && cfg.layers[3].attention && cfg.layers[3].up_expert_type == 22 &&
              cfg.layers[3].down_expert_type == 21 && cfg.layers[4].down_expert_type == 21 &&
              cfg.layers[5].down_expert_type == 22,
          "real: IQ2_S ups and IQ2_S/IQ3_S downs in layers 3-4");
    check(cfg.layers[0].n_ff_dense == 12288 && cfg.layers[1].n_ff_dense == 12288 &&
              cfg.layers[38].n_ff_dense == 12288 && cfg.layers[39].n_ff_dense == 12288,
          "real: dense layers 0,1,38,39 width 12288");
}

}  // namespace

int main(int argc, char** argv) {
    test_synthetic();
    if (argc == 3 && std::strcmp(argv[1], "--real") == 0) test_real(argv[2]);
    if (failures) {
        std::fprintf(stderr, "nemochonk_model_test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("nemochonk_model_test: ok\n");
    return 0;
}

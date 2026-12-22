// engine/src/poly/nemochonk.cpp - NemoChonk's forward pass.
//
// Reference: llama.cpp PR #35028 (branch xsn/nemochonk, src/models/nemochonk.cpp, src/models/delta-net-base.cpp,
// ggml gated_delta_net and lightning_indexer).  See strata/poly/nemochonk_model.hpp for the validated header.
#include "nemochonk.hpp"

#include "gguf_types.hpp"
#include "runtime.hpp"

#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>

#include <cuda_runtime.h>
#include "prefill_q8_gemm.hpp"

namespace strata::poly {

namespace {
struct NemoTrace {
    static constexpr int kDev = 16;
    bool on = false;
    cudaEvent_t ev[kDev][24]{};
    NemoTrace() {
        const char* v = std::getenv("STRATA_NEMO_TRACE");
        on = v && v[0] == '1';
    }
    static int& cur_dev() {
        static thread_local int cur = 0;
        return cur;
    }
    // Events belong to the device they were created on: in a layer split each stage's engine (and stream) is on a
    // different card.  Create a set the first time a device records a mark.  The device cursor is per thread so two
    // stages' trace prints do not read each other's events.
    int pick_dev() {
        int d = 0;
        if (cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= kDev) {
            (void) cudaGetLastError();
            d = 0;
        }
        if (!ev[d][0]) {
            for (int i = 0; i < 24; ++i) cudaEventCreate(&ev[d][i]);
            (void) cudaGetLastError();
        }
        cur_dev() = d;
        return d;
    }
    void mark(int i, void* st) {
        if (!on) return;
        const int d = pick_dev();
        cudaEventRecord(ev[d][i], (cudaStream_t) st);
        (void) cudaGetLastError();
    }
    float ms(int a, int b) {
        float t = 0.f;
        if (on) cudaEventElapsedTime(&t, ev[cur_dev()][a], ev[cur_dev()][b]);
        return t;
    }
    void wait(int i) {
        if (on) cudaEventSynchronize(ev[cur_dev()][i]);
    }
};
NemoTrace& ntr() { static NemoTrace t; return t; }
}  // namespace

size_t Nemochonk::recurrent_floats() const {
    size_t total = 0;
    for (const NemochonkLayer& L : config_.layers) {
        if (L.attention) continue;
        total += (size_t) config_.ssm_channels() * 3u;
        total += (size_t) config_.ssm_groups * 64u * 128u;
    }
    return total;
}

void Nemochonk::begin_pass() {
    blocks_.assign((size_t) config_.n_layer, Block{});
    hc_head_read_ = Dev{};
}

void Nemochonk::load_geometry() {
    NemochonkConfig cfg;
    const std::string err = nemochonk_parse(
        [&](const std::string& key) { return gg_->get(key); },
        [&](const std::string& name) { return gg_->find(name); }, cfg);
    if (!err.empty()) throw std::runtime_error("NemoChonk: " + err);
    config_ = cfg;

    if (cfg.head_dim % 32 != 0 || cfg.head_dim > 256 || cfg.n_head % 2 != 0)
        throw std::runtime_error("NemoChonk: attention head geometry is not supported (head_dim must be a multiple "
                                 "of 32 up to 256, head_count even)");
    if (cfg.idx_dim != 128 || cfg.idx_heads <= 0 || cfg.idx_heads > 4)
        throw std::runtime_error("NemoChonk: indexer geometry is not supported (dim 128, at most 4 heads)");
    if (cfg.ssm_state != 128 || cfg.ssm_householder != 3 || cfg.ssm_inner / cfg.ssm_groups != 64)
        throw std::runtime_error("NemoChonk: GDP geometry is not supported (state 128, 3 updates, 64 values a group)");
    if (cfg.moe_latent % 32 != 0 || cfg.n_ff_exp % 32 != 0 || cfg.n_expert > 1024 || cfg.n_used > 32)
        throw std::runtime_error("NemoChonk: latent MoE geometry is not supported");
    if (opt_.kv_format != KvFmt::kAuto && opt_.kv_format != KvFmt::kFp16 && opt_.kv_format != KvFmt::kQ8_0 &&
        opt_.kv_format != KvFmt::kQ4_0)
        throw std::runtime_error("NemoChonk supports fp16, q8_0 and q4_0 KV caches (use --kv fp16, q8_0 or q4_0)");
    kv_format_ = opt_.kv_format == KvFmt::kQ8_0 ? NemoKvFormat::kQ8_0 :
                 opt_.kv_format == KvFmt::kQ4_0 ? NemoKvFormat::kQ4_0 : NemoKvFormat::kFp16;
    if (opt_.batch > 0) throw std::runtime_error("NemoChonk does not support --batch / parallel sequences yet");
    if (!opt_.draft_model.empty() || !opt_.dmtp_dir.empty())
        throw std::runtime_error("NemoChonk MTP / external draft models are not supported yet");

    // Normalise the options this implementation runs on.  Unsupported paths stay unreachable.
    if (opt_.prompt_int8 != 0) {
        kernels::gemm_iq_i8_turing(true);   // Turing sm_75 single-up needs the m8n8k16 i8 MMA
        kernels::gemm_iq_i8_allow(39, true);   // MXFP4 experts (the native-precision UD-Q4_K_XL GGUF)
    }
    opt_.kv_format = kv_format_ == NemoKvFormat::kQ8_0 ? KvFmt::kQ8_0 :
                     kv_format_ == NemoKvFormat::kQ4_0 ? KvFmt::kQ4_0 : KvFmt::kFp16;
    opt_.kv_resident = 0;
    opt_.kv_block_cache = 0;
    opt_.basinkv = false;
    // Prompt-lookup drafting (--lookup) is opt-in here: only an explicit --window 2..8 turns it on.  Each guess keeps
    // a copy of the recurrent state in VRAM (window - 1 copies a card).
    if (opt_.window < 2) opt_.window = 1;
    if (opt_.window > 1 && lo_ == 0)
        std::fprintf(stderr, "strata-poly: nemochonk: experimental prompt-lookup drafting, up to %d tokens a window\n",
                     opt_.window);
    opt_.draft = false;
    opt_.defer_rank = -1;
    opt_.cold_lut = false;
    opt_.cold_q2_lut = false;
    opt_.prefill_cache_bias = 0.f;
    opt_.prefill_prefetch = false;
    opt_.ram_experts_mib = -1;
    opt_.snap_dtype = SnapDtype::kF32;
    // kv_grow stays as main left it: true by default, false with --kv-whole (preallocated attention cache).
    opt_.prompt_batch = std::min(opt_.prompt_batch, 4096);   // explicit --prompt-batch is kept; scratch is GPU memory
    if (!opt_.prompt_batch_explicit) opt_.prompt_batch = std::min(opt_.prompt_batch, 512);   // NemoChonk's prompt scratch + single-up staging fit 8 GB cards at 512

    // The 64x64 q8_planes tile runs two CTAs a multiprocessor and measured 9-10% faster than 128x128 on every
    // NemoChonk dense shape (all fit the 3070's 46 SMs and 8 GB card); keep 128x128 available through
    // STRATA_Q8_TILE=2.
    prefill_q8::set_tile_hint(prefill_q8::TileHint::Tile64);
    n_layer_ = cfg.n_layer;
    n_embd_ = cfg.n_embd;
    n_vocab_ = cfg.n_vocab;
    rms_eps_ = cfg.rms_eps;
    n_expert_ = cfg.n_expert;
    n_used_ = cfg.n_used;
    n_ff_exp_ = cfg.n_ff_exp;
    n_ff_shexp_ = cfg.n_ff_exp;
    n_ff_ = cfg.n_ff_dense;
    clamp_exp_.assign((size_t) cfg.n_layer, cfg.relu_clamp);
    clamp_shexp_.assign((size_t) cfg.n_layer, cfg.relu_clamp);

    hyper_ = cfg.hyper_count;
    n_head_ = cfg.n_head;
    head_dim_ = cfg.head_dim;
    q_dim_ = cfg.n_head * cfg.head_dim;
    idx_heads_ = cfg.idx_heads;
    idx_dim_ = cfg.idx_dim;
    idx_top_k_ = cfg.idx_top_k;
    ssm_groups_ = cfg.ssm_groups;
    ssm_state_ = cfg.ssm_state;
    ssm_inner_ = cfg.ssm_inner;
    ssm_v_ = cfg.ssm_inner / cfg.ssm_groups;
    ssm_r_ = cfg.ssm_householder;
    ssm_channels_ = cfg.ssm_channels();
    q_width_ = cfg.ssm_state * cfg.ssm_groups;
    moe_latent_ = cfg.moe_latent;
    has_decay_min_ = cfg.has_ssm_decay_min;
    decay_min_ = cfg.ssm_decay_min;
    norm_eps_ = cfg.norm_eps;
    sel_stride_ = idx_top_k_;
}

void Nemochonk::prepare_lm_head() {
#if !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    if (!prefill_q8::q8_planes_enabled()) return;
    auto ok_mat = [](const Dev& d) {
        return d.p != nullptr && d.type == 8u /* Q8_0 */ && d.n_in >= 256 && (d.n_in % 256) == 0 && d.n_out > 0;
    };
    std::vector<Dev*> targets;
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        Block& B = blocks_[(size_t) il];
        Layer& L = layers_[(size_t) il];
        if (B.attention) {
            for (Dev* d : {&B.wq, &B.wk, &B.wv, &B.wo, &B.idx_q_b, &B.idx_k, &B.idx_proj})
                if (ok_mat(*d)) targets.push_back(d);
        } else {
            for (Dev* d : {&B.gwq, &B.gwk, &B.gwv, &B.gwo, &B.gw_gate, &B.g_alpha, &B.g_beta})
                if (ok_mat(*d)) targets.push_back(d);
        }
        if (B.has_ffn) {
            if (!B.is_moe) {
                for (Dev* d : {&B.ffn_up, &B.ffn_down})
                    if (ok_mat(*d)) targets.push_back(d);
            } else {
                for (Dev* d : {&L.sh_up, &L.sh_down, &B.latent_down, &B.latent_up, &B.gate_inp})
                    if (ok_mat(*d)) targets.push_back(d);
            }
        }
    }
    if (ok_mat(output_)) targets.push_back(&output_);
    if (targets.empty()) return;

    size_t max_bytes = 0;
    size_t total_bytes = 0;
    for (const Dev* d : targets) {
        const size_t b = prefill_q8::q8_planes_bytes(d->n_out, d->n_in);
        max_bytes = std::max(max_bytes, b);
        total_bytes += b;
    }
    sync_st("q8_planes repack prep");
    void* tmp = nullptr;
    if (cudaMalloc(&tmp, max_bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        std::fprintf(stderr, "strata-poly: nemochonk: q8_planes repack skipped (no %.1f MiB temp scratch)\n",
                     (double) max_bytes / 1048576.0);
        return;
    }
    size_t repacked = 0;
    for (Dev* d : targets) {
        if (prefill_q8::repack_q8_0_to_planes_inplace(d->p, d->n_out, d->n_in, tmp, max_bytes, st_)) {
            d->type = prefill_q8::kTypeQ8Planes;
            ++repacked;
        }
    }
    sync_st("q8_planes repack done");
    cudaFree(tmp);
    prefill_q8::warm_mmvq();
    if (repacked > 0)
        std::fprintf(stderr,
                     "strata-poly: nemochonk: repacked %zu Q8_0 dense tensors -> q8_planes in-place (%.1f MiB weights, "
                     "0 MiB extra VRAM)\n",
                     repacked, (double) total_bytes / 1048576.0);
#endif
}

void Nemochonk::load_layer(int il) {
    Layer& L = layers_[(size_t) il];
    Block& B = blocks_[(size_t) il];
    const NemochonkLayer& CL = config_.layers[(size_t) il];
    auto f32 = [&](const char* n, int64_t a, int64_t b = 1) { return upload(tensor(il, n), blk(il, n), a, b, kF32); };
    auto mat = [&](const char* n, int64_t a, int64_t b) { return upload(tensor(il, n), blk(il, n), a, b, kAnyMat); };

    L.fixed = false;
    L.moe = false;
    L.mmq = false;
    B.attention = CL.attention;
    B.has_ffn = CL.n_ff_dense > 0 || CL.n_ff_exp > 0;
    B.is_moe = CL.n_ff_exp > 0;

    L.attn_norm = f32("attn_norm.weight", n_embd_);
    B.hc_attn_read = f32("hc_attn_read.weight", hyper_);
    B.hc_attn_write = f32("hc_attn_write.weight", hyper_);
    B.hc_attn_mix = f32("hc_attn_mix.weight", hyper_, hyper_);

    if (CL.attention) {
        B.wq = mat("attn_q.weight", n_embd_, q_dim_);
        B.wk = mat("attn_k.weight", n_embd_, head_dim_);
        B.wv = mat("attn_v.weight", n_embd_, head_dim_);
        B.wo = mat("attn_output.weight", q_dim_, n_embd_);
        B.idx_q_norm_w = f32("indexer.q_norm.weight", n_embd_);
        B.idx_q_norm_b = f32("indexer.q_norm.bias", n_embd_);
        B.idx_k_norm_w = f32("indexer.k_norm.weight", idx_dim_);
        B.idx_k_norm_b = f32("indexer.k_norm.bias", idx_dim_);
        B.idx_q_b = mat("indexer.attn_q_b.weight", n_embd_, (int64_t) idx_dim_ * idx_heads_);
        B.idx_k = mat("indexer.attn_k.weight", n_embd_, idx_dim_);
        B.idx_proj = mat("indexer.proj.weight", n_embd_, idx_heads_);
    } else {
        B.gwq = mat("attn_q.weight", n_embd_, q_width_);
        B.gwk = mat("attn_k.weight", n_embd_, (int64_t) q_width_ * ssm_r_);
        B.gwv = mat("attn_v.weight", n_embd_, (int64_t) ssm_inner_ * ssm_r_);
        B.gwo = mat("attn_output.weight", ssm_inner_, n_embd_);
        B.gw_gate = mat("attn_gate.weight", n_embd_, ssm_inner_);
        B.g_conv_w = f32("ssm_conv1d.weight", 4, ssm_channels_);
        B.g_alpha = mat("ssm_alpha.weight", n_embd_, ssm_groups_);
        B.g_beta = mat("ssm_beta.weight", n_embd_, (int64_t) ssm_groups_ * ssm_r_);
        B.g_a = f32("ssm_a.weight", ssm_groups_);
        B.g_dt = f32("ssm_dt.bias", ssm_groups_);
        B.g_norm = f32("ssm_norm.weight", ssm_inner_);
    }

    if (B.has_ffn) {
        L.ffn_norm = f32("ffn_norm.weight", n_embd_);
        B.hc_ffn_read = f32("hc_ffn_read.weight", hyper_);
        B.hc_ffn_write = f32("hc_ffn_write.weight", hyper_);
        B.hc_ffn_mix = f32("hc_ffn_mix.weight", hyper_, hyper_);
        if (CL.n_ff_dense > 0) {
            B.ffn_up = mat("ffn_up.weight", n_embd_, CL.n_ff_dense);
            B.ffn_down = mat("ffn_down.weight", CL.n_ff_dense, n_embd_);
        } else {
            B.is_moe = true;
            B.hc_moe_read = f32("hc_moe_read.weight", hyper_);
            B.pre_exp_norm = f32("ffn_pre_exp_norm.weight", n_embd_);
            B.gate_inp = upload(tensor(il, "ffn_gate_inp.weight"), blk(il, "ffn_gate_inp.weight"), n_embd_,
                                n_expert_, kQ8);
            const TensorInfo* bt = tensor(il, "exp_probs_b.bias");
            if (!bt || bt->type != kTypeF32 || (int64_t) bt->elements() != n_expert_)
                throw std::runtime_error(blk(il, "exp_probs_b.bias") + " is not F32 [" + std::to_string(n_expert_) + "]");
            B.probs_b.resize((size_t) n_expert_);
            std::memcpy(B.probs_b.data(), home(*bt).data(*bt), (size_t) n_expert_ * sizeof(float));
            B.latent_down = mat("ffn_latent_down.weight", n_embd_, moe_latent_);
            B.latent_up = mat("ffn_latent_up.weight", moe_latent_, n_embd_);
            B.routed_norm = f32("ffn_routed_norm.weight", moe_latent_);

            L.moe = true;
            L.single_up = true;
            L.moe_in = moe_latent_;
            L.moe_out = moe_latent_;
            L.relu_clamp = config_.relu_clamp;
            L.gate_inp = B.gate_inp;
            L.sh_gate = Dev{};
            L.sh_up = mat("ffn_up_shexp.weight", n_embd_, n_ff_shexp_);
            L.sh_down = mat("ffn_down_shexp.weight", n_ff_shexp_, n_embd_);

            const TensorInfo* tu = tensor(il, "ffn_up_exps.weight");
            const TensorInfo* td = tensor(il, "ffn_down_exps.weight");
            if (!tu || !td) throw std::runtime_error(blk(il, "ffn_*_exps.weight") + " is missing");
            const Shards& su = home(*tu);
            const Shards& sd = home(*td);
            if (su.payload(*tu) % (size_t) n_expert_ || sd.payload(*td) % (size_t) n_expert_)
                throw std::runtime_error(blk(il, "ffn_*_exps.weight") + ": an expert's bytes are not whole");
            L.gu_type = tu->type;
            L.u_type = tu->type;
            L.d_type = td->type;
            L.exp_gate = su.data(*tu);
            L.exp_up = L.exp_gate;
            L.exp_down = sd.data(*td);
            L.gu_stride = L.gu_bytes = su.payload(*tu) / (size_t) n_expert_;
            L.u_stride = L.gu_stride;
            L.u_bytes = 0;
            L.d_bytes = sd.payload(*td) / (size_t) n_expert_;
            L.gu_step = L.gu2();
            {
                const size_t unit = std::lcm(std::lcm(type_block_bytes(L.gu_type), type_block_bytes(L.u_type)),
                                             size_t(16));
                L.gu_step = (L.gu_step + unit - 1) / unit * unit;
            }
            std::string cerr;
            if (!cpu_expert_types_ok((int) L.gu_type, (int) L.d_type, moe_latent_, n_ff_exp_, cerr))
                throw std::runtime_error(blk(il, "ffn_*_exps.weight: ") + cerr);
            L.slot.assign((size_t) n_expert_, nullptr);
            ++n_moe_;
        }
    }

    if (il == config_.n_layer - 1) {
        const TensorInfo* hh = gg_->find("hc_head_read.weight");
        hc_head_read_ = upload(hh, "hc_head_read.weight", hyper_, 1, kF32);
    }
}

int Nemochonk::widest() const {
    return std::max({n_embd_, n_ff_, n_ff_exp_, n_ff_shexp_, q_dim_, q_width_, ssm_inner_, moe_latent_, 256});
}

void Nemochonk::alloc_caches() {
    float* st = state_;
    size_t at = 0;
    for (int il = 0; il < config_.n_layer; ++il) {
        Block& B = blocks_[(size_t) il];
        const NemochonkLayer& CL = config_.layers[(size_t) il];
        if (!CL.attention) {
            const size_t conv = (size_t) ssm_channels_ * 3u;
            const size_t rec = (size_t) ssm_groups_ * 64u * 128u;
            B.conv_state = st + at;
            at += conv;
            B.rec_state = st + at;
            at += rec;
        } else if (runs(il)) {
            const size_t krb = nemochonk_kv_row_bytes(head_dim_, kv_format_);
            const size_t irb = nemochonk_kv_row_bytes(idx_dim_, kv_format_);
            B.k_cache = (uint8_t*) kv_alloc(krb, 1);
            B.v_cache = (uint8_t*) kv_alloc(krb, 1);
            B.idx_cache = (uint8_t*) kv_alloc(irb, 1);
        }
    }
    if (at != recurrent_floats()) throw std::logic_error("NemoChonk: recurrent state layout mismatch");
    if (!sel_) sel_ = (int32_t*) dmalloc((size_t) std::max(1, rows_) * (size_t) sel_stride_ * sizeof(int32_t), "scratch");
    if (!sel_n_) sel_n_ = (int32_t*) dmalloc((size_t) std::max(1, rows_) * sizeof(int32_t), "scratch");
    if (!idx_score_) {
        // 64 MiB of scores: a prompt batch is scored rows_per_call = cap / context at a time, one block a row, so a
        // small cap leaves most of the card idle at long context (1M floats was 5 rows a call at 200K).
        idx_ws_cap_ = std::max<size_t>(size_t(1) << 24, (size_t) std::max(1, opt_.max_context));
        idx_score_ = (float*) dmalloc(idx_ws_cap_ * sizeof(float), "indexer scores");
    }
    if (!attn_split_) attn_split_ = (float*) dmalloc((size_t) 64 * 16 * 258 * sizeof(float), "attention splits");
}

void Nemochonk::assign_scratch() {
    const size_t n = (size_t) rows_;
    shared_x_ = fbuf(n * n_embd_);
    routed_x_ = fbuf(n * n_embd_);
    layer_in_ = fbuf(n * n_embd_);
    tmp_x_ = fbuf(n * n_embd_);
    q_attn_ = fbuf(n * q_dim_);
    k_attn_ = fbuf(n * head_dim_);
    v_attn_ = fbuf(n * head_dim_);
    attn_o_ = fbuf(n * q_dim_);
    idx_q_ = fbuf(n * idx_heads_ * idx_dim_);
    idx_w_ = fbuf(n * idx_heads_);
    idx_k_ = fbuf(n * idx_dim_);
    idx_k_normed_ = fbuf(n * idx_dim_);
    gdp_q_ = fbuf(n * q_width_);
    gdp_k_ = fbuf(n * q_width_ * ssm_r_);
    gdp_v_ = fbuf(n * ssm_inner_ * ssm_r_);
    gdp_alpha_ = fbuf(n * ssm_groups_);
    gdp_beta_ = fbuf(n * ssm_groups_ * ssm_r_);
    gdp_gate_ = fbuf(n * ssm_inner_);
    gdp_out_ = fbuf(n * ssm_inner_);
    gdp_qn_ = fbuf(n * q_width_);
    gdp_kn_ = fbuf(n * q_width_ * ssm_r_);
    gdp_vn_ = fbuf(n * ssm_inner_ * ssm_r_);
    gdp_bw_ = fbuf(n * ssm_groups_ * ssm_r_);
    gdp_dec_ = fbuf(n * ssm_groups_);
    latent_normed_ = fbuf(n * moe_latent_);
    // Everything from shared_x_ through latent_normed_ is free while Engine::moe() runs its single-up prompt experts
    // (the shared expert's output, shared_out_, is kept apart after it since layer_tail reads it after the experts).
    if (scratch_) {
        moe_ws_base_ = shared_x_;
        moe_ws_floats_ = scratch_at_ - (size_t) ((const float*) shared_x_ - scratch_);
    } else {
        moe_ws_base_ = nullptr;
        moe_ws_floats_ = 0;
    }
    shared_out_ = fbuf(n * n_embd_);
    arch_shared_out_ = shared_out_;
}

float* Nemochonk::prompt_moe_workspace(size_t* floats) {
    if (floats) *floats = moe_ws_floats_;
    return moe_ws_base_;
}

void Nemochonk::attention_layer(Block& B, int il, int n) {
    (void) il;
    NemoTrace& T = ntr();
    T.mark(12, st_);
    const Dev* const qkv_w[3] = {&B.wq, &B.wk, &B.wv};
    float* const qkv_y[3] = {q_attn_, k_attn_, v_attn_};
    lin_multi(qkv_w, qkv_y, 3, layer_in_, n);

    layer_norm(layer_in_, fp(B.idx_q_norm_w), fp(B.idx_q_norm_b), tmp_x_, n_embd_, n, norm_eps_, st_);
    lin(B.idx_q_b, tmp_x_, idx_q_, n);
    const Dev* const idx_w[2] = {&B.idx_proj, &B.idx_k};
    float* const idx_y[2] = {idx_w_, idx_k_};
    lin_multi(idx_w, idx_y, 2, layer_in_, n);
    layer_norm(idx_k_, fp(B.idx_k_norm_w), fp(B.idx_k_norm_b), idx_k_normed_, idx_dim_, n, norm_eps_, st_);
    nemochonk_store_kv(k_attn_, B.k_cache, head_dim_, pos_, n, kv_format_, st_);
    nemochonk_store_kv(v_attn_, B.v_cache, head_dim_, pos_, n, kv_format_, st_);
    nemochonk_store_kv(idx_k_normed_, B.idx_cache, idx_dim_, pos_, n, kv_format_, st_);
    T.mark(13, st_);

    ck(cudaMemsetAsync(sel_n_, 0, (size_t) n * sizeof(int32_t), cs(st_)), "indexer");
    const float wscale = 1.0f / std::sqrt((float) (idx_dim_ * idx_heads_));
    const int first = (int) std::max<int64_t>(0, (int64_t) idx_top_k_ - pos_);
    if (first < n) {
        const int need = n - first;
        const int score_stride = (int) (pos_ + n);
        const size_t cap_rows = idx_ws_cap_ / (size_t) std::max(1, score_stride);
        const int batch = (int) std::max<size_t>(1, std::min<size_t>((size_t) need, cap_rows));
        for (int done = 0; done < need; done += batch) {
            const int m = std::min(batch, need - done);
            const int row0 = first + done;
            nemochonk_idx_select_rows(idx_q_ + (size_t) row0 * idx_heads_ * idx_dim_,
                                      idx_w_ + (size_t) row0 * idx_heads_, B.idx_cache, kv_format_, idx_score_,
                                      sel_ + (size_t) row0 * sel_stride_, sel_n_ + row0, m, pos_ + row0, idx_top_k_,
                                      idx_dim_, idx_heads_, wscale, sel_stride_, score_stride, st_,
                                      /*spread=*/snap_bits_ != 0);
        }
    }
    T.mark(14, st_);
    const float scale = 1.0f / std::sqrt((float) head_dim_);
    nemochonk_attend(q_attn_, B.k_cache, B.v_cache, kv_format_, sel_, sel_n_, sel_stride_, pos_, n, attn_o_, head_dim_,
                     n_head_, scale, st_, attn_split_, (size_t) 64 * 16 * 258, first < n);
    T.mark(15, st_);
    lin(B.wo, attn_o_, ao_, n);
    T.mark(16, st_);
    if (T.on) {
        T.wait(16);
        std::fprintf(stderr, "NEMOTRACE_ATT il=%d n=%d proj=%.2f sel=%.2f attend=%.2f wo=%.2f\n", il, n,
                     T.ms(12,13), T.ms(13,14), T.ms(14,15), T.ms(15,16));
    }
}

void Nemochonk::gdp_layer_run(Block& B, int n) {
    NemoTrace& T = ntr();
    T.mark(17, st_);
    const Dev* const gproj_w[6] = {&B.gwq, &B.gwk, &B.gwv, &B.g_alpha, &B.g_beta, &B.gw_gate};
    float* const gproj_y[6] = {gdp_q_, gdp_k_, gdp_v_, gdp_alpha_, gdp_beta_, gdp_gate_};
    lin_multi(gproj_w, gproj_y, 6, layer_in_, n);
    T.mark(18, st_);
    const auto recur = [&](int first, int rows) {
        const size_t r = (size_t) first;
        gdp_layer(gdp_q_ + r * q_width_, gdp_k_ + r * q_width_ * ssm_r_, gdp_v_ + r * ssm_inner_ * ssm_r_,
                  gdp_alpha_ + r * ssm_groups_, gdp_beta_ + r * ssm_groups_ * ssm_r_, fp(B.g_conv_w), fp(B.g_a),
                  fp(B.g_dt), gdp_gate_ + r * ssm_inner_, fp(B.g_norm), gdp_qn_, gdp_kn_, gdp_vn_, gdp_bw_, gdp_dec_,
                  B.conv_state, B.rec_state, gdp_out_ + r * ssm_inner_, rows, ssm_groups_, ssm_r_, rms_eps_,
                  has_decay_min_, decay_min_, st_);
    };
    if (snap_bits_ == 0) {
        recur(0, n);
    } else {
        // A window: token by token, as decode runs them, keeping the state after each token keep() may go back to.
        // The layer's conv state and recurrent state are next to each other in state_ (alloc_caches()).
        const size_t floats = (size_t) ssm_channels_ * 3u + (size_t) ssm_groups_ * 64u * 128u;
        const size_t at = (size_t) (B.conv_state - state_);
        size_t slot = 0;
        for (int t = 0; t < n; ++t) {
            recur(t, 1);
            if (snap_bits_ >> t & 1u) save_snap(snap_ptr(snap_at_, slot++ * snap_stride_ + at), B.conv_state, floats);
        }
    }
    T.mark(19, st_);
    lin(B.gwo, gdp_out_, ao_, n);
    T.mark(20, st_);
    if (T.on) {
        T.wait(20);
        std::fprintf(stderr, "NEMOTRACE_GDP n=%d proj=%.2f gdp=%.2f wo=%.2f\n", n,
                     T.ms(17,18), T.ms(18,19), T.ms(19,20));
    }
}

void Nemochonk::layer_head(Layer& L, int il, int n) {
    Block& B = blocks_[(size_t) il];
    const NemochonkLayer& CL = config_.layers[(size_t) il];
    NemoTrace& T = ntr();
    T.mark(0, st_);

    // routed-stream shortcut is read before the attention write updates the streams; MoE layers read the routed
    // and attention-norm views of the same streams in one kernel
    if (CL.n_ff_exp > 0) {
        hc_static_read2(r_, fp(B.hc_moe_read), fp(B.hc_attn_read), fp(B.pre_exp_norm), fp(L.attn_norm), routed_x_,
                        layer_in_, n_embd_, n, hyper_, rms_eps_, st_);
    } else {
        hc_static_read(r_, fp(B.hc_attn_read), cur_, fp(L.attn_norm), layer_in_, n_embd_, n, hyper_, rms_eps_, st_);
    }
    T.mark(1, st_);

    // The MoE router only reads the routed shortcut above; issue it before the attention/GDP work so its host
    // copy is ready while the card computes the dense part of this pack (single-up prompt routing overlaps).
    if (B.is_moe) {
        const Dev* const rw[2] = {&B.latent_down, &B.gate_inp};
        float* const ry[2] = {xn_, rl_};
        lin_multi(rw, ry, 2, routed_x_, n);
        router_precomputed_ = true;
        if (!su_batch_active()) kernels::native_quantize_q8_1(xn_, xq_, moe_latent_ * n, 1, st_);
        moe_router(L, n);
        router_precomputed_ = false;
    }
    T.mark(2, st_);
    if (CL.attention)
        attention_layer(B, il, n);
    else
        gdp_layer_run(B, n);
    T.mark(3, st_);
    if (B.has_ffn) {
        // attention write + the following FFN read of the updated streams in one kernel
        hc_static_write_read(ao_, fp(B.hc_attn_write), fp(B.hc_attn_mix), r_, fp(B.hc_ffn_read), fp(L.ffn_norm),
                             shared_x_, n_embd_, n, hyper_, rms_eps_, st_);
        T.mark(4, st_);
        dbg("ffn_in", il, shared_x_, n_embd_);
        T.mark(5, st_);
        if (!B.is_moe) {
            lin(B.ffn_up, shared_x_, g_, n);
            relu2_clamp_rows(g_, h_, n_ff_, n, config_.relu_clamp, st_);
            lin(B.ffn_down, h_, fo_, n);
            hc_static_write(fo_, fp(B.hc_ffn_write), fp(B.hc_ffn_mix), r_, n_embd_, n, hyper_, st_);
        }
        T.mark(6, st_);
    } else {
        hc_static_write(ao_, fp(B.hc_attn_write), fp(B.hc_attn_mix), r_, n_embd_, n, hyper_, st_);
        T.mark(4, st_);
        T.mark(5, st_);
        T.mark(6, st_);
    }
    if (T.on) {
        T.wait(6);
        std::fprintf(stderr, "NEMOTRACE il=%d n=%d attn=%d moe=%d head_ms: moe_rd=%.2f attn_rd=%.2f core=%.2f attn_wr=%.2f ffn_rd=%.2f ffn=%.2f\n",
                     il, n, (int) CL.attention, (int) CL.n_ff_exp, T.ms(0,1), T.ms(1,2), T.ms(2,3), T.ms(3,4), T.ms(4,5), T.ms(5,6));
    }
}

void Nemochonk::moe_shared(const Layer& L, int il, int n) {
    (void) il;
    NemoTrace& T = ntr();
    T.mark(21, st_);
    if (!su_batch_active())
        ck(cudaMemsetAsync(fo_, 0, (size_t) n * moe_latent_ * sizeof(float), cs(st_)), "moe sum");
    lin(L.sh_up, shared_x_, g_, n);
    relu2_clamp_rows(g_, h_, n_ff_shexp_, n, config_.relu_clamp, st_);
    lin(L.sh_down, h_, arch_shared_out_, n);
    T.mark(22, st_);
}

void Nemochonk::layer_tail(Layer& L, int il, int n) {
    Block& B = blocks_[(size_t) il];
    if (!B.is_moe) return;
    NemoTrace& T = ntr();
    T.mark(7, st_);
    rms_norm(fo_, fp(B.routed_norm), latent_normed_, moe_latent_, n, rms_eps_, st_);
    T.mark(8, st_);
    lin(B.latent_up, latent_normed_, fo_, n);
    T.mark(9, st_);
    hc_static_write2(fo_, arch_shared_out_, fp(B.hc_ffn_write), fp(B.hc_ffn_mix), r_, n_embd_, n, hyper_, st_);
    T.mark(10, st_);
    T.mark(11, st_);
    if (T.on) {
        T.wait(11);
        std::fprintf(stderr, "NEMOTRACE il=%d n=%d tail_ms: moe_between=%.2f rms=%.2f up=%.2f axpy=%.2f hc=%.2f shared=%.2f exp=%.2f\n",
                     il, n, T.ms(6,7), T.ms(7,8), T.ms(8,9), T.ms(9,10), T.ms(10,11), T.ms(21,22), T.ms(22,7));
    }
}

void Nemochonk::router_scores(const Layer& L, int n) {
    if (router_precomputed_) return;
    lin(L.gate_inp, routed_x_, rl_, n);
}

void Nemochonk::route(int il, const float* logits, int32_t, int* ids, float* w, float* tmp) const {
    const Block& B = blocks_[(size_t) il];
    float* probs = tmp;
    float* pick = tmp + n_expert_;
    float sum = 0.f;
    for (int e = 0; e < n_expert_; ++e) {
        const float p = 1.f / (1.f + std::exp(-logits[e]));
        probs[e] = p;
        pick[e] = (config_.router_bias_on_logits ? logits[e] : p) + B.probs_b[(size_t) e];
    }
    for (int k = 0; k < n_used_; ++k) {
        int best = 0;
        for (int e = 1; e < n_expert_; ++e)
            if (pick[e] > pick[best]) best = e;
        pick[best] = -INFINITY;
        ids[k] = best;
        w[k] = probs[best];
        sum += w[k];
    }
    const float denom = std::max(sum, 6.103515625e-5f);
    for (int k = 0; k < n_used_; ++k) w[k] = w[k] / denom * config_.expert_weights_scale;
}

void Nemochonk::output_rows(int first, int rows, float* h) {
    hc_static_read(r_ + (size_t) first * hyper_ * n_embd_, fp(hc_head_read_), cur_, fp(out_norm_), h, n_embd_, rows,
                   hyper_, rms_eps_, st_);
}

void Nemochonk::save_layer(int il, int64_t, uint8_t* dst) {
    const Block& B = blocks_[(size_t) il];
    if (!B.conv_state) return;
    const size_t floats = (size_t) ssm_channels_ * 3u + (size_t) ssm_groups_ * 64u * 128u;
    const ptrdiff_t off = B.conv_state - state_;
    if (off < 0 || (size_t) off + floats > state_n_)
        throw std::logic_error("NemoChonk: save_layer state offset out of range");
    ck(cudaMemcpyAsync(dst + (size_t) off * sizeof(float), B.conv_state, floats * sizeof(float),
                       cudaMemcpyDeviceToHost, cs(st_)),
       "save state");
}

size_t Nemochonk::card_row_bytes() const {
    const size_t per_layer = 2u * nemochonk_kv_row_bytes(head_dim_, kv_format_) +
                             nemochonk_kv_row_bytes(idx_dim_, kv_format_);
    size_t layers = 0;
    for (const Block& B : blocks_)
        if (B.k_cache) ++layers;
    return layers * per_layer;
}

void Nemochonk::save_card_rows(int64_t first, int64_t n, uint8_t* dst) {
    if (first < 0 || n < 0 || first + n > opt_.max_context)
        throw std::logic_error("save_rows: the rows are outside the context");
    ck(cudaStreamSynchronize(cs(st_)), "save rows");
    const size_t krb = nemochonk_kv_row_bytes(head_dim_, kv_format_);
    const size_t irb = nemochonk_kv_row_bytes(idx_dim_, kv_format_);
    const size_t kb = (size_t) n * krb;
    const size_t vb = kb;
    const size_t ib = (size_t) n * irb;
    for (int il = 0; il < config_.n_layer; ++il) {
        const Block& B = blocks_[(size_t) il];
        if (!B.k_cache) continue;
        if (n > 0) {
            ck(cudaMemcpy(dst, B.k_cache + (size_t) first * krb, kb, cudaMemcpyDeviceToHost), "save rows");
            dst += kb;
            ck(cudaMemcpy(dst, B.v_cache + (size_t) first * krb, vb, cudaMemcpyDeviceToHost), "save rows");
            dst += vb;
            ck(cudaMemcpy(dst, B.idx_cache + (size_t) first * irb, ib, cudaMemcpyDeviceToHost), "save rows");
            dst += ib;
        } else {
            dst += kb + vb + ib;
        }
    }
}

void Nemochonk::load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
    if (from < 0 || first < from || n < 0 || first + n > from + count || first + n > opt_.max_context)
        throw std::logic_error("load_rows: the rows are outside what was saved");
    cover(first + n);
    ck(cudaStreamSynchronize(cs(st_)), "load rows");
    const size_t krb = nemochonk_kv_row_bytes(head_dim_, kv_format_);
    const size_t irb = nemochonk_kv_row_bytes(idx_dim_, kv_format_);
    const size_t kb = (size_t) n * krb;
    const size_t vb = kb;
    const size_t ib = (size_t) n * irb;
    const size_t skip_k = (size_t) (first - from) * krb;
    const size_t skip_i = (size_t) (first - from) * irb;
    for (int il = 0; il < config_.n_layer; ++il) {
        const Block& B = blocks_[(size_t) il];
        if (!B.k_cache) continue;
        if (n > 0) {
            ck(cudaMemcpy(B.k_cache + (size_t) first * krb, src + skip_k, kb, cudaMemcpyHostToDevice), "load rows");
            src += (size_t) count * krb;
            ck(cudaMemcpy(B.v_cache + (size_t) first * krb, src + skip_k, vb, cudaMemcpyHostToDevice), "load rows");
            src += (size_t) count * krb;
            ck(cudaMemcpy(B.idx_cache + (size_t) first * irb, src + skip_i, ib, cudaMemcpyHostToDevice),
               "load rows");
            src += (size_t) count * irb;
        } else {
            src += 2 * (size_t) count * krb + (size_t) count * irb;
        }
    }
}

}  // namespace strata::poly

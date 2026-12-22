// include/strata/poly/nemochonk_kernels.hpp - the NemoChonk-specific kernels (static hyper-connections,
// relu^2 clamped activations, the gated delta-product recurrence, DSA attention and its lightning indexer).
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly {

/// NemoChonk's KV cache row format.  fp16 is the original uint16 halves; Q8_0 and Q4_0 keep one row as
/// defined by nemochonk_kv_row_bytes() (codes followed by fp16 scales for Q8_0, block_q4_0 blocks for Q4_0).
enum class NemoKvFormat { kFp16 = 0, kQ8_0 = 1, kQ4_0 = 2 };

inline size_t nemochonk_kv_row_bytes(int dim, NemoKvFormat fmt) {
    switch (fmt) {
        case NemoKvFormat::kQ8_0: return (size_t) dim + (size_t) (dim / 32) * 2;
        case NemoKvFormat::kQ4_0: return (size_t) (dim / 32) * 18;
        default: return (size_t) dim * 2;
    }
}

/// Stores tokens' rows from the given position in the layer's KV cache in the selected format.
void nemochonk_store_kv(const float* x, void* cache, int dim, int64_t pos, int rows, NemoKvFormat fmt, void* stream);

/// out[i] = (relu(clamp * tanh(x[i] / clamp)))^2 per row of n values (clamp <= 0: plain relu^2).
void relu2_clamp_rows(const float* x, float* out, int n, int rows, float clamp, void* stream);

/// Static hyper-connection read: tmp = sum_s w[s] * r[token][s], then out = rms_norm(tmp, norm, eps).
/// r is rows tokens of hc streams of n_embd values; w is hc values; norm n_embd values (may be null).
void hc_static_read(const float* r, const float* w, float* tmp, const float* norm, float* out, int n_embd, int rows,
                    int hc, float eps, void* stream);

/// Static hyper-connection write, in place on r: r[dst] = sum_src mix[src + hc*dst] * r[src] + write[dst] * update.
void hc_static_write(const float* update, const float* write_w, const float* mix, float* r, int n_embd, int rows,
                     int hc, void* stream);
/// hc_static_write(update_a + update_b, ...) in one kernel (update_a written in place by axpy then read again before).
void hc_static_write2(const float* update_a, const float* update_b, const float* write_w, const float* mix, float* r,
                      int n_embd, int rows, int hc, void* stream);

/// Two hyper-connection reads of the same r in one pass (outA = rms(sum_h wA[h]*r[h], normA), outB likewise):
/// one read of the three streams instead of two.
void hc_static_read2(const float* r, const float* wA, const float* wB, const float* normA, const float* normB,
                     float* outA, float* outB, int n_embd, int rows, int hc, float eps, void* stream);

/// Hyper-connection write in place on r, then a read of the updated streams into out in the same kernel (the write
/// and the following read of the same row share one pass over the streams).
void hc_static_write_read(const float* update, const float* write_w, const float* mix, float* r, const float* wRead,
                          const float* norm, float* out, int n_embd, int rows, int hc, float eps, void* stream);

/// The gated delta-product recurrence layer on n rows.  q/k/v are the projections (q h*d, k r*h*d in update-major
/// [update][head][dim], v r*h*v in update-major order); alpha (h a row), beta (r*h a row, update-major), conv_w
/// (4 per channel), a and dt_b (h) and gate_proj (h*v a row) are the layer's weights or projections; conv_state is
/// 3 floats per channel (oldest first); rec_state is h*v*d floats, column-major in 64 columns per head.  out is
/// rows of h*v values (head-major), gated and RMS-normed with ssm_norm.  d must be 128 and v 64.
void gdp_layer(const float* q_proj, const float* k_proj, const float* v_proj, const float* alpha,
               const float* beta, const float* conv_w, const float* a, const float* dt_b, const float* gate_proj,
               const float* ssm_norm, float* qn, float* kn, float* vn, float* beta_sig, float* decay,
               float* conv_state, float* rec_state, float* out, int rows, int heads, int updates, float rms_eps,
               bool has_decay_min, float decay_min, void* stream);

/// Causal DSA attention: q [rows][n_head*dim] fp32, k_cache/v_cache [context] rows of `dim` values in `fmt`
/// (one KV head), sel/sel_n optional top-k key lists per query (sel_n[t] == 0: all keys 0..pos+t);
/// out [rows][n_head*dim]. split_scratch (optional, split_floats floats) enables the split-key path for small row
/// counts (decode/verify): each query token's keys are split across blocks, partial online-softmax states are
/// merged into out.
void nemochonk_attend(const float* q, const void* k_cache, const void* v_cache, NemoKvFormat fmt, const int32_t* sel,
                      const int32_t* sel_n, int sel_stride, int64_t pos, int rows, float* out, int dim, int n_head,
                      float scale, void* stream, float* split_scratch = nullptr, size_t split_floats = 0,
                      bool sel_active = true);

/// One query row of the lightning indexer: score all causal keys 0..pos_row, select the top_k highest into sel_row,
/// and write top_k to *n_out.  q_row [heads*dim], w_row [heads] (raw projection, scaled here by wscale = 1/sqrt(dim*heads)).
void nemochonk_idx_select_row(const float* q_row, const float* w_row, const void* k_cache, NemoKvFormat fmt,
                              float* score_buf, int32_t* sel_row, int32_t* n_out, int64_t pos_row, int top_k, int dim,
                              int heads, float wscale, void* stream);
/// Batch indexer selection: one block a query row, all rows in one launch.  q_rows [rows][heads*dim], w_rows
/// [rows][heads], score_ws [rows][score_stride] scratch; sel_rows [rows][sel_stride], sel_n [rows].  spread: a few
/// rows (a drafting window) are each scored by many blocks, as decode's one row is, not by one block a row.
void nemochonk_idx_select_rows(const float* q_rows, const float* w_rows, const void* k_cache, NemoKvFormat fmt,
                               float* score_ws, int32_t* sel_rows, int32_t* sel_n, int rows, int64_t base_pos, int top_k,
                               int dim, int heads, float wscale, int sel_stride, int score_stride, void* stream,
                               bool spread = false);

/// Copy floats from mapped pinned host memory to device memory from a kernel (no H2D copy engine: the weight upload
/// DMA holds that engine in FIFO order behind a whole layer's weights).
void nemochonk_copy_host_to_dev(float* dst_dev, const float* src_mapped, int64_t floats, void* stream);
/// Copy int32 words from device memory to mapped pinned host memory from a kernel (no D2H copy engine).
void nemochonk_copy_dev_to_host(int32_t* dst_mapped, const int32_t* src_dev, int64_t ints, void* stream);
/// Copy router scores and expert inputs straight to mapped pinned host memory from a kernel (no copy engine: the
/// weight upload DMA would hold a device-to-host copy behind it).
void nemochonk_copy_router(float* h_rl_dev, const float* rl, float* h_x_dev, const float* xn, int rl_count, int x_count,
                           void* stream);
/// Copy the single-up prompt metadata from mapped pinned host arrays to device arrays (avoids the copy engine,
/// which is busy with the weight upload): bounds [n_bounds] ints, and from/tok_use ints and tok_w floats [rr].
void nemochonk_copy_meta(int32_t* d_bounds, int32_t* d_from, int32_t* d_tok_use, float* d_tok_w,
                         const int32_t* h_bounds, const int32_t* h_from, const int32_t* h_tok_use,
                         const float* h_tok_w, int n_bounds, int rr, void* stream);
/// Write two int32 values to device memory from a kernel (no H2D copy engine): dst[0] = a, dst[1] = b.
void nemochonk_set_i32_pair(int32_t* dst, int32_t a, int32_t b, void* stream);
/// out[t*width + c] += sum_k tok_w[t*used + k] * down[tok_use[t*used + k] * width + c]
/// (single-up prompt experts: weighted sum of an expert's down projection per token).
void nemochonk_moe_sum_add(const float* down, const int32_t* tok_use, const float* tok_w, float* out, int tokens,
                           int used, int width, void* stream);
void nemochonk_moe_sum_add_range(const float* down, const int32_t* tok_use, const float* tok_w, float* out, int tokens,
                                 int used, int width, int rowbase, int nrows, void* stream);
void nemochonk_moe_add_mapped(float* dst, const float* src_mapped_host, int64_t n, void* stream);
/// Token embeddings from mapped pinned Q8_0 rows (row = n_embd/32 blocks of 34 bytes) straight into device residual
/// rows [rows][streams][n_embd], each stream the same dequantised value (scale applied).
void nemochonk_embed_q8_rows(const uint8_t* rows_mapped_host, float* out, int rows, int n_embd, int streams,
                             float scale, void* stream);
void nemochonk_moe_sum_add_csr(const float* down, const int32_t* tok_ids, const int32_t* offs,
                               const int32_t* ent_row, const float* ent_w, float* out, int ntokens, int width,
                               void* stream);
// relu^2 clamp then i8m_quantize4-format quantization (same numbers as relu2_clamp_rows + gemm_iq_i8_quantize).
void nemochonk_quantize_relu2_clamp(const float* x, int64_t ld, int64_t rows, int K, void* xq, float clamp,
                                    void* stream);
/// Per-token partial sums of the second card's expert rows (rows [0, ec_rows) of the grouped order):
/// partial[t*width + c] = sum_k, tok_use[t*used + k] < ec_rows of tok_w[...] * down[row*width + c].
void nemochonk_ecard_sum_rows(float* partial, const float* down, const int32_t* tok_use, const float* tok_w, int tokens,
                              int used, int width, int ec_rows, void* stream);
/// out[t*width + c] += partial[t*width + c] + sum_k, tok_use[t*used + k] >= ec_rows of tok_w[...] * down[...].
void nemochonk_moe_sum_add_ecard(const float* down, const int32_t* tok_use, const float* tok_w, const float* partial,
                                 float* out, int tokens, int used, int width, int ec_rows, void* stream);
/// Copies the single-up batch metadata from mapped pinned host buffers to device buffers in one kernel launch.
void nemochonk_copy_batch_meta(int32_t* d_bounds, int n_bounds, int32_t* d_from, int n_from, int32_t* d_tok_use,
                               float* d_tok_w, int n_sum_ent, int32_t* d_sum_tok, int32_t* d_sum_off, int n_sum_tok,
                               int n_sum_off, int64_t* d_at_up, int64_t* d_at_dn, int n_at,
                               const int32_t* h_bounds, const int32_t* h_from, const int32_t* h_tok_use,
                               const float* h_tok_w, const int32_t* h_sum_tok, const int32_t* h_sum_off,
                               const int64_t* h_at_up, const int64_t* h_at_dn, void* stream);

}  // namespace strata::poly

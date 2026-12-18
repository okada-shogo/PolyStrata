# NemoChonk Nano 95B A7B Preview (scaffold)

**Status: recognition + metadata/tensor validation only; the engine cannot run it yet.** `strata-poly` recognises
`general.architecture = "nemochonk"`, validates its GGUF header against the reference layout, and then refuses with
a clear error after validation (`engine/src/poly/nemochonk.cpp`). The catalog lists the model as unavailable with
the reason; no weights are loaded and no tokens are generated. The forward-pass kernels are the next phase.

The reference implementation is llama.cpp PR #35028 (branch `xsn/nemochonk`, `src/models/nemochonk.cpp`,
`conversion/nemochonk.py`), whose graph and kernels are the target for parity.

## Facts from the IQ2_M GGUF header

Measured from `NemoChonk-Nano-95B-A7B-Preview-IQ2_M.gguf` (34,709,497,440 bytes, 1,048 tensors):

| Field | Value |
| --- | ---: |
| blocks | **40** (not 72) |
| embedding length | 3072 |
| attention | 8 sparse-DSA layers (`head_count_kv=1`) + 32 recurrent layers (`head_count_kv=0`) |
| sparse attention layers | 3, 7, 12, 17, 22, 27, 32, 36; 16 heads of 256, 1 KV head, no RoPE |
| indexer | 4 heads of 128, `top_k = 2048` (no mask when the cache holds <= 2048 keys) |
| recurrent layers | gated delta-product: conv 4, 24 groups, state 128, inner 1536, time-step rank 24, 3 Householder updates |
| FFN pattern | 28 MoE, 4 dense (layers 0, 1, 38, 39; width 12288), 8 without FFN |
| routed experts | 512, top-10, latent width 768, expert width 4096, `expert_weights_scale = 3.16`, normalized sigmoid |
| router | bias space `score`; F32 `ffn_gate_inp.weight`, `exp_probs_b.bias` |
| hyper-connections | 3 residual streams, static F32 read/write vectors and F16 3x3 mix per attention/FFN block |
| activation | relu-clamped at 16 (`16 * tanh(relu(x) / 16)`), squared; single up matrix, no gate matrix |
| context | 1,048,576 |
| vocabulary | 262,144 tokens, GPT-2 BPE, `tokenizer.ggml.pre = "tekken-num3"`, 532,391 merges |
| MTP / vision | none in this field: no `nextn_predict_layers` or MTP tensors, no vision tensors |

Tensor types: F32 518, Q8_0 402, F16 72, IQ2_S 54, IQ3_S 2. `ffn_up_exps.weight` is IQ2_S in all 28 MoE
layers; `ffn_down_exps.weight` is IQ2_S except layers 3 and 4 (IQ3_S). Dense, router, latent and shared-expert
matrices are Q8_0/F32; `token_embd.weight` and `output.weight` are Q8_0 `[3072, 262144]`.

## Tensor layout expected per layer

* common: `attn_norm.weight`, `hc_attn_read/write/mix.weight`;
* sparse attention (`head_count_kv = 1`): `attn_q/k/v/output.weight` and `indexer.{q_norm,k_norm}.{weight,bias}`,
  `indexer.attn_q_b.weight`, `indexer.attn_k.weight`, `indexer.proj.weight`;
* recurrent (`head_count_kv = 0`): `attn_q/k/v/output/gate.weight`, `ssm_conv1d.weight`, `ssm_alpha.weight`,
  `ssm_beta.weight`, `ssm_a.weight`, `ssm_dt.bias`, `ssm_norm.weight`;
* dense FFN: `ffn_norm.weight`, `hc_ffn_read/write/mix.weight`, `ffn_up.weight`, `ffn_down.weight`;
* MoE: `ffn_norm.weight`, `hc_ffn_read/write/mix.weight`, `hc_moe_read.weight`, `ffn_pre_exp_norm.weight`,
  `ffn_gate_inp.weight`, `exp_probs_b.bias`, `ffn_latent_down.weight`, `ffn_latent_up.weight`, `ffn_routed_norm.weight`,
  `ffn_up_exps.weight` `[768, 4096, 512]`, `ffn_down_exps.weight` `[4096, 768, 512]`,
  `ffn_up_shexp.weight` `[3072, 4096]`, `ffn_down_shexp.weight` `[4096, 3072]`.

Top level: `token_embd.weight`, `output.weight`, `output_norm.weight`, `hc_head_read.weight`.

## Wired so far

* `engine/include/strata/poly/nemochonk_model.hpp`: header-only metadata + tensor-inventory validator; checks all
  1,048 tensors of the IQ2_M file against the llama.cpp layout.
* `engine/src/poly/nemochonk.hpp/.cpp`: `Engine::open()` dispatch for `nemochonk`; validates and refuses clearly
  until the compute path exists.
* `engine/tests/core/nemochonk_model_test.cpp`: synthetic negative/positive cases plus `--real FILE` header check.
* `terminal/serve/models.py`: catalog entry for the arch (backend `nemochonk`, scaffold/unavailable reason) and
  parameter parsing fallback from `general.name` (the file's `general.size_label` is `512x5.2B`).
* `terminal/serve/server_parts/http_api.py`: family model name `nemochonk-nano-95b-a7b-preview`.
* `terminal/tools/strata_tokenizer.py`: `tekken-num3` pre-tokenizer (right-aligned numeric groups of three) with
  `ignore_merges`; `terminal/serve/fixtures/nemochonk_chat_template.jinja` is the GGUF's embedded template.
* `terminal/serve/server.py`: `[INST]` turn opener for `pre == "tekken-num3"`.

Not implemented yet: weight loading, caches/state allocation, GDP recurrence, DSA/indexer attention, hyper-connection
stream mixing, latent MoE with relu^2, output head, MTP/vision, server output parser for `[THINK]`/`[TOOL_CALLS]`,
and a `setup.py` family entry. See `~/runs/nemochonk-polystrata-plan.md` for the detailed port plan and test status.

# NemoChonk Nano 95B A7B Preview (strata-poly, experimental)

**Status: host wiring and a strata-poly forward path are implemented; the engine has run on the 8 GB RTX 3070 test
box, but llama.cpp logits/token parity and the full server/tool round trip are not verified end-to-end yet.**
`terminal/serve/models.py` therefore keeps `nemochonk` in `SCAFFOLD` (unavailable in the catalog) with a TODO to
flip it to runnable only after that verification.

The reference implementation is llama.cpp PR #35028 (branch `xsn/nemochonk`, `src/models/nemochonk.cpp`,
`conversion/nemochonk.py`, template `models/templates/mistralai-NemoChonk.jinja`), whose graph and kernels are the
target for parity.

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
| MTP / vision | none in this file: no `nextn_predict_layers` or MTP tensors, no vision tensors |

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

## Prompt-lookup drafting (experimental, off by default)

`--window N` (2 to 8, try 4) lets the engine check up to N - 1 guessed tokens in one pass. The guesses are copied from
an earlier repeat of the same text (`--lookup`, on by default at 3 tokens), so it can help code edits and quoted text and
does little for new prose. Without `--window`, NemoChonk writes one token at a time as before.

* VRAM: each guess keeps a copy of the recurrent state, about 30 MiB a card, so about 91 MiB a card with `--window 4`.
* A window runs its tokens through a layer together, never in two halves (`window_halves()`).
* Batched arithmetic can round differently from one token at a time, so greedy answers can differ at near ties.
* Not yet built with CUDA or run with the model.

## Wired

* `engine/include/strata/poly/nemochonk_model.hpp`: header-only metadata + tensor-inventory validator; checks all
  1,048 tensors of the IQ2_M file against the llama.cpp layout.
* `engine/src/poly/nemochonk.hpp/.cpp`: `Engine::open()` dispatch for `nemochonk`, weights/caches, GDP, DSA/indexer,
  static hyper-connections, latent single-up MoE and output head; kernels in `nemochonk_kernels.cu` (plus Metal
  stubs) and single-up CPU experts in `engine/src/poly/cpu_experts.cpp`.
* `engine/src/poly/nemochonk_cpu_test.cpp`: host test of the single-up CPU expert math (relu^2 clamp, output width,
  weighted sum), no GPU or model.
* `engine/tests/core/nemochonk_model_test.cpp`: synthetic negative/positive header cases plus `--real FILE` check.
* `terminal/serve/nemochonk_chat_template.jinja`: full Mistral/NemoChonk template with tools, `[THINK]`,
  `[TOOL_CALLS]/[ARGS]` and `[TOOL_RESULTS]`; setup writes it over the GGUF's short embedded template and
  `server.load_chat_template()` falls back to it for a short/missing embedded one.
* `terminal/serve/frontend.py`: `NemochonkOutputParser` (`[THINK]...[/THINK]`, `[TOOL_CALLS]NAME[ARGS]{json}`,
  `[TOOL_RESULTS]` markers, streamed `tool_start`/`tool_args`/`tool_call`, declared-tool checks) and
  `nemochonk_template_kwargs` / effort mapping (`none`/`minimal`/`low` -> `low`, `medium`/`high` -> `high`,
  `xhigh`/`max` -> `max`; default `low`).
* `terminal/serve/server.py`: NemoChonk `call_format` from pre-tokenizer `tekken-num3`, OpenAI-shaped tools,
  `eos` stop id, `[TOOL_CALLS]` tool_choice="none" ban id, reasoning-effort metadata/default `low`, template
  selection.
* `terminal/serve/models.py`: `BACKENDS["nemochonk"]`; still in `SCAFFOLD` (unavailable) with the TODO above.
* `terminal/serve/server_parts/http_api.py`: `FAMILY_MODEL_NAMES["nemochonk"]` and effort validation.
* `terminal/setup.py`: `FAMILIES["nemochonk"]` (AtomicChat IQ2_M pin), `POLY_GGUF_ARCHS["nemochonk"]`,
  template copy, `reasoning_effort: "low"` in new configs, one-card/one-request notes.
* `terminal/tools/strata_inspect.py`: `POLY_ARCHS["nemochonk"]` and verdict; `data/gguf_fingerprints.json` row.
* `terminal/tools/strata_tokenizer.py`: `tekken-num3` pre-tokenizer with `ignore_merges`.

Not yet verified: llama.cpp logits/token parity on a fixed prompt, tool/parser behavior on real model output,
MTP/vision (absent from this file), and full CUDA/HIP/Metal build checks after the forward path.

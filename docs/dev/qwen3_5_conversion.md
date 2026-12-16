# Qwen3.5-0.8B-Base → Mammoth conversion: gap analysis and plan

**Status (2026-12-04): steps 1–7 done (tokenizer, partial RoPE + output gate, GatedDeltaNet module, hybrid stacks, cached decoding, converter, smoke fine-tune). Open: a real run on LUMI, and the `fla` path there.** Branch `qwen3.5-import`, based on `hf-to-mammoth-api` (PR #160).
Sources: `config.json` and `tokenizer.json` of `Qwen/Qwen3.5-0.8B-Base`, and
`transformers/models/qwen3_5/modeling_qwen3_5.py` (transformers 5.25.1).

## Architecture facts (text model)

- `model_type: qwen3_5`, `Qwen3_5ForConditionalGeneration`: a text model plus a vision tower. Only the text
  model is converted (`Qwen3_5ForCausalLM` ignores `model.visual.*` and `mtp.*` when loading).
- 24 layers, hidden 1024, vocab 248320 (embedding rows), tied input/output embeddings.
- **Hybrid layers** (`layer_types`): 18 `linear_attention` (Gated DeltaNet) and 6 `full_attention`,
  one full layer every 4 (`full_attention_interval: 4`, layers 3, 7, …, 23).
- Every layer: pre-norm, `x + mixer(norm(x))`, then `x + mlp(norm(x))`. No sandwich norm, no
  embedding scaling.
- RMSNorm is **unit-offset** `(1 + w)` (`Qwen3_5RMSNorm`, weights initialized at 0), eps 1e-6, for the
  layer norms, final norm and q/k norms. Not for the gated norm inside DeltaNet (plain `w`).
- MLP: SwiGLU, `intermediate_size` 3584 (`ff_mult` 3.5).

### Full-attention layers (`Qwen3_5Attention`)

- 8 query heads, 2 KV heads (GQA), head_dim 256, scale `head_dim ** -0.5`.
- **Output gate:** `q_proj` outputs `2 × heads × head_dim`. Per head the output is `[query_h, gate_h]`
  (view `(…, heads, 2·head_dim)` then `chunk(2)`), so the weight rows are interleaved per head. After
  attention: `out = attn * sigmoid(gate)`, then `o_proj`.
- q/k RMSNorm per head (unit-offset), before RoPE.
- **Partial RoPE:** `partial_rotary_factor: 0.25` → only the first 64 of 256 dims are rotated
  (`rotate_half` style on those 64; the other 192 pass through). theta 1e7.
- mRoPE (`mrope_section [11, 11, 10]`, interleaved): for text, the three position streams are
  identical, so it reduces to plain 1-D RoPE. To confirm numerically.

### Linear-attention layers (`Qwen3_5GatedDeltaNet`)

- 16 key heads × 128, 16 value heads × 128 (`key_dim` = `value_dim` = 2048).
- `in_proj_qkv` (1024 → 6144), then a **causal depthwise Conv1d** (kernel 4, no bias) + SiLU over
  the q/k/v channels, then split into q, k, v.
- `in_proj_z` (gate for the output norm), `in_proj_b` → `beta = sigmoid(b)`,
  `in_proj_a` → decay `g = -exp(A_log) * softplus(a + dt_bias)`.
- q, k L2-normalized; q scaled by `head_k_dim ** -0.5`.
- **Gated delta rule** recurrence over the sequence (state `[heads, 128, 128]` per sequence), computed
  in fp32: chunked form for prefill/training (chunk 64), per-token form for decoding.
- Output: `RMSNormGated(out, z)` = `w * rmsnorm(out) * silu(z)` per head (eps 1e-6), then `out_proj`
  (2048 → 1024).
- Padding tokens are zeroed before the layer (`apply_mask_to_padding_states`). Left padding matters:
  unlike attention, a recurrence can't simply mask padded positions after the fact.

### Tokenizer

- BPE, 248044 base tokens + added tokens. Embedding has 248320 rows. Which ids are used depends on
  the Hub version (found on LUMI, 2026-12-16):
  - `tokenizer.json` lists 22 added tokens (ids up to 248065) in the version first downloaded, and 26
    (up to 248069: `<tool_response>`, `</tool_response>`, `<think>`, `</think>`) in the current one.
  - `tokenizer_config.json`'s `added_tokens_decoder` lists ids up to **248076** in both versions (the
    audio and TTS markers, e.g. `<|audio_start|>` = 248070). transformers' tokenizer includes them; the
    `tokenizers` library reading `tokenizer.json` alone does not.
  - So rows 248077–248319 belong to no token.
- **No `<s>`, `</s>`, `<pad>`, `<unk>`, no BOS** (`bos_token: null`, `add_bos_token: false`).
  `pad_token` = `<|endoftext|>` (248044). `eos_token` is `<|endoftext|>` in the first version and
  `<|im_end|>` (248046, the chat end marker) in the current one; Mammoth's `</s>` is `<|endoftext|>` in
  both. The post-processor adds nothing.
- Mammoth's `HFTokenizerVocab` looks up `<s>`, `</s>`, `<pad>`, `<unk>` by name, so all of them come
  back `None` today.

## What Mammoth already has

| Needed | In Mammoth |
|---|---|
| GQA, q/k norm, explicit `norm_eps`, custom attention scale | `attention.py` (`kv_heads`, `qk_norm`, `attn_scale`) |
| Unit-offset RMSNorm | Load `w + 1` (as for Gemma3) |
| SwiGLU, `ff_mult` 3.5 | `ffn.py` (`int(1024 * 3.5) = 3584` exactly) |
| Pre-norm decoder blocks, decoder-only mode, zeroed cross-attn (encoder-decoder layout) | `block.py`, `model_builder.py` (`decoder_only`) |
| `rotate_half` RoPE | `rotary.py` (same convention as HF) |
| Import entry point | `import_hf.py` `CONVERTERS` |

## Gaps

| # | Gap | Size |
|---|---|---|
| 1 | **Gated DeltaNet layer**: conv1d, gated delta rule (chunked + recurrent, fp32), gated RMSNorm, `A_log`, `dt_bias`, padding handling | Large. New module, the core of the work |
| 2 | **Per-layer mixer type** in a stack: a block holds either attention or DeltaNet, chosen from a pattern (`dec_full_attn_every_n_layers`), wired through `model_builder.py` and opts | Medium |
| 3 | **Decode-time state** for DeltaNet: conv state (last 3 inputs) + recurrent state per layer, beside the KV cache (`cache.py`), including beam reordering | Medium |
| 4 | **Attention output gate** (`sigmoid(gate)` before `to_out`) | Small |
| 5 | **Partial RoPE** (`rotary_dim` < `dim_head`) | Small |
| 6 | **Tokenizer markers**: no BOS/EOS/PAD/UNK names Mammoth can find (see decisions) | Small, but needs a decision |
| 7 | **Vocabulary size**: 248066 tokens vs 248320 embedding rows | Small: copy only the first 248066 rows |
| 8 | **Tied embeddings**: Mammoth has separate `to_logits`; copy the same weight into both (they diverge during fine-tuning) | Small |
| 9 | **Speed**: the pure-PyTorch delta rule is much slower than the `fla` Triton kernels; whether `fla` runs on LUMI (ROCm) is unknown | To measure |

Not converted: vision tower, MTP head (`mtp_num_hidden_layers: 1`, only used for speculative decoding).

Out of scope for the first version: exporting a Qwen3.5-based Mammoth model back to HF
(`to_hf/native_transformer.py` is a vendored copy of the backend and would need DeltaNet too) and
LiteRT.

## Decisions needed

1. **Start/end markers.** Proposal: EOS = `<|endoftext|>` (Qwen's own end-of-document token).
   For BOS there is no Qwen token; options:
   a. BOS = `<|endoftext|>` too. In Qwen's packed pretraining every document follows an
      `<|endoftext|>`, so this matches what the model saw. Needs a check that Mammoth works with
      BOS == EOS (stripping, generation stop).
   b. Use one of the 254 unused embedding rows as a new BOS. Its embedding is untrained, so it
      would hurt the start of fine-tuning, the same problem we just fixed for Gemma3.
   Recommendation: (a), confirmed with a loss check like the Gemma3 one.

   **Decided (2026-12-04): (a), implemented in `from_hf/qwen3_5/tokenizer.py`.** One id can have only
   one name, and padding must differ from the end marker (padding is ignored in the loss, so a shared
   id would stop the model from learning to end). So: `</s>` = `<|endoftext|>` (248044); `<s>`,
   `<pad>`, `<unk>` = the first unused rows (248077–248079); the other unused rows get placeholder
   names, so the vocabulary has exactly 248320 entries. Tokens only `tokenizer_config.json` lists are
   added to the copy under their own names, so they tokenize as in transformers and keep their rows.
   (Until 2026-12-16 only `tokenizer.json` was read, so the markers took rows 248066–248068 or
   248070–248072, which belong to `<tool_response>`… or `<|audio_start|>`…, depending on the Hub
   version. Checkpoints converted before then have those marker ids.) The converter (step 6) must copy the
   `<|endoftext|>` *input* embedding into the `<s>` row and keep HF's output rows unchanged: the model
   then sees the same start as with (a), and never predicts `<s>` more than HF would.
   Tested in `mammoth/tests/test_qwen3_5_tokenizer.py`.
2. **Layouts.** Same as Gemma3: encoder-decoder (default, for fine-tuning as a translation task)
   and decoder-only. The encoder stays a plain attention stack.
3. **Delta-rule implementation.** Port the PyTorch reference first (exactness); see decision 4 for
   how the fast path is chosen.
4. **Linear-attention implementation (decided).** `auto` (default): the `fla` kernels when installed
   and on GPU, otherwise the PyTorch reference, with a loud warning when that happens on GPU. A
   setting forces `fla` or `torch`, so the two can be compared on LUMI.

## Plan (tests first, per step)

Done so far:
- Step 1: `from_hf/qwen3_5/tokenizer.py`, `tests/test_qwen3_5_tokenizer.py`.
- Step 2: `RotaryEmbedding(rotary_dim=)`, `MultiHeadAttention(output_gate=)` (separate `to_gate`; the
  converter splits HF's per-head interleaved `q_proj` rows), opts `dec_rotary_dim`,
  `dec_attn_output_gate`; `tests/test_partial_rotary_and_output_gate.py`.
- Step 3: `modules/transformer/linear_attention.py` (`GatedDeltaNet`, `LinearAttnState`);
  `tests/test_gated_deltanet.py`. Matches `Qwen3_5GatedDeltaNet` in fp32 (1e-5) and bit-exactly in
  bf16 with the torch path. Weight names: `to_qkv` (in_proj_qkv), `to_z` (in_proj_z), `to_beta`
  (in_proj_b), `to_decay` (in_proj_a), `conv` (conv1d), `dt_bias`, `A_log`, `out_norm.weight`
  (norm.weight, plain w), `to_out` (out_proj). **The `fla` path is untested**: needs a GPU with
  flash-linear-attention (LUMI); add a GPU test comparing `impl="fla"` with `impl="torch"` there.
- Step 4: `DecoderBlock(linear_attn=...)` builds a GatedDeltaNet instead of `self_attn` (which is
  then None); cross-attn, norms and ff unchanged. model_builder opts: `dec_full_attn_every_n_layers`
  (Qwen3.5: 4; full attention when `(i + 1) % N == 0`), `dec_linear_attn_key_heads`,
  `dec_linear_attn_value_heads`, `dec_linear_attn_key_dim_head`, `dec_linear_attn_value_dim_head`,
  `dec_linear_attn_conv_kernel` (default 4), `dec_linear_attn_impl` (default auto). Cannot be combined
  with `dec_sliding_window`. `tests/test_hybrid_decoder.py`: whole blocks match
  `Qwen3_5DecoderLayer` for both layer types; state_dict round trip.

- Step 5: `LayerCache.linear` holds each linear layer's `LinearAttnState`; `KVCache.reorder_beams`
  and `batch_size` handle it; `KVCache.past_len` counts processed tokens from the first layer with
  self-attention K/V (layer 0 is linear in Qwen3.5; the old layer-0 rule gave every new token
  position 0, which `tests/test_hybrid_decoding.py` catches). The delta rule now computes in at least
  fp32 (fp32 for bf16/fp32 models, unchanged; fp64 stays fp64). Tests: cached incremental logits ==
  full forward (also after a multi-token prefix), greedy and beam search identical with and without
  the cache.

- Step 6: `from_hf/qwen3_5/convert_qwen3_5.py` (`convert(..., decoder_only=)`), registered in
  `import_hf.CONVERTERS` as `qwen3_5` / `qwen3_5_text`; reuses the Gemma3 converters' task setup.
  `tests/test_qwen3_5_conversion.py` against the real Qwen3.5-0.8B-Base: fp32 logits match transformers
  in both layouts (max abs diff 8.9e-5; bf16: 0.47, argmax identical), `<s>` input row = `<|endoftext|>`'s,
  output projection = HF `lm_head`, and a saved checkpoint rebuilt from its frame options gives identical
  logits (the test fails if e.g. `dec_rotary_dim` is lost on reload). Notes:
  - transformers' `Qwen3_5TextConfig` has no `attn_output_gate` field (config.json does); its attention
    always gates, so the converter always sets `dec_attn_output_gate`.
  - Only the pattern "full attention every N layers" is accepted; any other `layer_types` is an error.
  - Greedy decoding with `mammoth_translate` on the reloaded checkpoint ends at once, as HF does after
    `<|endoftext|>` with no prompt. Scoring with `--tgt` crashes for every model (pre-existing:
    `Translator._score_target` passes the time-major `[T, B, 1]` target to the batch-first decoder).

- Step 7 (CPU, M1 16 GB laptop): `mammoth_train` with `train_from` on a bf16 encoder-decoder conversion
  (2-layer, 256-dim encoder), embeddings and output projection frozen (`train_components:
  ['decoder_0_qwen3_5_dec', 'encoder_0_fake_enc']`, 626M trainable; full fine-tuning needs ~16 GB with
  AdamW, as Mammoth unties the embeddings, ~1.2B parameters). Peak RSS 7.1 GB, ~3.5 min/step for 8 short
  sentences. Forward/backward, AdamW step, validation with generation (cached DeltaNet decoding),
  BLEU/chrF and checkpoint saving all ran.
  - Step-1 loss on one sentence repeated 8 times: 5.75/token over 80 tokens; transformers gives 5.78
    (bf16) / 5.79 (fp32) for the same `<|endoftext|>` + sentence + `<|endoftext|>`.
  - Found on the way: `read_examples_from_files` passed the line's `\n` to the tokenizer; byte-level
    tokenizers made it a token (`Ċ`), one extra target per line (first run: 88 tokens instead of 80).
    Fixed in `inputters/dataset.py`, `tests/test_read_examples_line_endings.py`. Affects Gemma3 too.
  - `from_hf/qwen3_5/train.yaml`: the Gemma3 config adapted (24 decoder layers, Qwen paths, note on
    flash-linear-attention).

- Not supported for hybrid models (deferred): LiteRT export (`litert/wrapper.py` reads `block.self_attn`),
  HF export (`to_hf/native_transformer.py`), `utils/flops.py` estimates.


1. Converter tokenizer: marker renaming (decision 1) and vocabulary size, with a test like
   `test_gemma3_tokenizer.py`.
2. Partial RoPE and attention output gate: unit tests against the HF functions.
3. Gated DeltaNet module: unit tests against `Qwen3_5GatedDeltaNet` with copied weights
   (chunked forward, recurrent step, chunked == recurrent, padding).
4. Hybrid stacks: per-layer mixer type in `block.py` / `model_builder.py` / opts.
5. Decode state cache for DeltaNet, with a greedy-generation match against HF.
6. Converter `from_hf/qwen3_5/`, registered in `import_hf.CONVERTERS` (`qwen3_5`, `qwen3_5_text`),
   with the exact fp32 end-to-end logit test against the real checkpoint (~1.7 GB download).
7. Smoke fine-tuning (`train_from`), step-1 loss vs HF, then docs.

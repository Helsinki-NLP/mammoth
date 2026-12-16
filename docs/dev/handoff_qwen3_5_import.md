# Handoff: HF → Mammoth import API + Qwen3.5 conversion

Written 2026-12-04 from session `2705d7ab` ("Mammoth HF model conversion API").
Detailed technical plan and decision log: `docs/dev/qwen3_5_conversion.md` (read it first).

## Branches / PRs

| Branch | State |
|---|---|
| `hf-to-mammoth-api` | PR #160 → `main`, pushed at `ee636af2`. HF→Mammoth import API (`convert_hf_to_mammoth`, CLI `mammoth_import_hf`), Gemma3 marker fix, rewritten `gemma3/train.yaml`, user doc `docs/source/importing_from_huggingface.md`. |
| `qwen3.5-import` (current) | Based on `hf-to-mammoth-api`. Commits `eaf7c17b` (steps 1–3) and `1f4dd0cf` (steps 4–5). **Not pushed.** Working tree clean. When opening its PR, base it on `hf-to-mammoth-api` until #160 merges. |

## Done on PR #160 (Gemma3)

- Dispatcher reads `config.json` `model_type` → `CONVERTERS` table in `from_hf/import_hf.py`. Default layout = encoder-decoder (new encoder, cross-attn zero-init); `--decoder-only` = plain copy.
- Tokenizer marker fix: Mammoth looks up `<s>`/`</s>` by name; Gemma3's real ones are `<bos>`/`<eos>`. `converted_vocab.json` swaps names id 2↔203 and 1↔212 (ids/embeddings unchanged). Step-1 loss went 12.82 → 5.20 (Gemma3 itself: 4.89). Code: `from_hf/gemma3/tokenizer.py`.
- Gemma3 checkpoints converted before this fix must be **re-converted** (on LUMI).
- `train.yaml`: user set `learning_rate: 1e-5`, `tgt_seq_length_max: 512`, `valid_max_length: 256`.

## Qwen3.5-0.8B-Base plan: progress

Model is a hybrid: 24 layers, 18 Gated DeltaNet (linear attention) + every 4th normal gated attention.

1. **Tokenizer** ✅ Decision (a): `<|endoftext|>` (248044) renamed to `</s>`; start `<s>` = unused row 248066 whose embedding is a **copy of `<|endoftext|>`'s** (copy done in converter, step 6); `<pad>`=248067, `<unk>`=248068; other unused rows get placeholder names → vocab exactly 248,320. Output-layer row for `<s>` keeps HF's weights.
2. **Partial rotary (`rotary_dim`, 64 of 256) + attention output gate (`to_gate`)** ✅ off by default, old checkpoints unaffected. HF `q_proj` packs q and gate interleaved per head → converter must split into `to_q`/`to_gate`.
3. **GatedDeltaNet module** ✅ `mammoth/modules/transformer/linear_attention.py`. `impl="auto"|"fla"|"torch"`; auto uses `fla` if installed + GPU, else torch with `RuntimeWarning` on GPU. Matches HF (fp32 1e-5, bf16 bit-exact). **`fla` path untested** (needs GPU; AMD/LUMI support unknown) → TODO test on LUMI comparing `fla` vs `torch`.
   - Weight map: `in_proj_qkv→to_qkv`, `in_proj_z→to_z`, `in_proj_b→to_beta`, `in_proj_a→to_decay`, `conv1d→conv`, `norm→out_norm`, `out_proj→to_out`; `dt_bias`, `A_log` unchanged. **This `norm` uses weight as-is (no +1)**; all other Qwen norms need `w + 1`.
4. **Hybrid stacks** ✅ `DecoderBlock(linear_attn={...})`; opts `dec_full_attn_every_n_layers` (4 → layers 3,7,11,… attention), `dec_linear_attn_{key_heads,value_heads,key_dim_head,value_dim_head,conv_kernel,impl}`. Incompatible with `dec_sliding_window`.
5. **Cached generation** ✅ `cache.linear` slot for DeltaNet state; beam reorder; position count now from first layer with KV (layer 0 is DeltaNet). DeltaNet computes in ≥fp32. Tests: `test_hybrid_decoding.py`.
6. **Converter** ✅ (2026-12-04, uncommitted at time of writing) `from_hf/qwen3_5/convert_qwen3_5.py`; see plan doc. Original notes: `from_hf/qwen3_5/` (has `tokenizer.py`), register `qwen3_5` in `CONVERTERS`. Start with exact fp32 logit test vs the real checkpoint.
   - Text weights under `model.language_model.*`; skip 153 vision weights and `mtp.*`.
   - Embeddings tied: no separate lm_head → copy embedding into output projection.
   - 248,066 tokens vs 248,320 embedding rows.
7. **Smoke fine-tune + docs** ⏳

Out of scope for now (user decision): LiteRT export, export back to HF, FLOPs estimate for hybrid models.

## Open items / blockers

- ~~Weights download stalled~~ resolved: weights downloaded, sha256 verified. Target `hf_models/qwen3_5_0_8b_base/` (config/tokenizer/index present, no `model.safetensors`). Two partial files in `.cache/huggingface/download/`: 1.1 GB (stalled 16:22) and 335 MB (stalled 16:56); no download process running at 18:24. Restart (with a network timeout), then delete the `.incomplete` leftovers.
- Full test suite was green at 518 passed, 1 skipped (after step 5). Venv: `mammoth_pytorch/.venv`.

## Next action

Step 7: smoke fine-tune (`train_from`, step-1 loss vs HF), then a Qwen `train.yaml` (needs LUMI for a real run).

# Importing from Hugging Face

You can start a Mammoth model from a pretrained Hugging Face model instead of from random weights. The converter copies the Hugging Face weights into Mammoth's own transformer modules and saves a normal Mammoth checkpoint, which you can fine-tune with `mammoth_train` like any other checkpoint.

This is the opposite direction of [Exporting to Hugging Face](exporting_to_huggingface.md).

## Supported models

| `model_type` in `config.json` | Example |
|---|---|
| `gemma3`, `gemma3_text` | [`google/gemma-3-270m`](https://huggingface.co/google/gemma-3-270m) (text-only Gemma3) |
| `qwen3_5`, `qwen3_5_text` | [`Qwen/Qwen3.5-0.8B-Base`](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base) (the text model; the vision part is not converted) |

Any other model type is rejected with an error that lists the supported ones.

## Two layouts

The supported models are *decoder-only* language models: they have no encoder. Mammoth is built for translation, where every task has an encoder and a decoder. The converter offers two ways to bridge this:

- **Encoder-decoder (default).** The Hugging Face model becomes the decoder, and a small new encoder is added. The new encoder is connected to the decoder through cross-attention whose output weights are set to zero, so at the start it has no effect: the converted model computes exactly what the original model computes. During fine-tuning the cross-attention weights learn, and the encoder starts to matter. Use this layout to fine-tune the model as a translation task with `mammoth_train`.
- **Decoder-only (`--decoder-only`).** No encoder and no cross-attention are built. The model is the same as the original, layer for layer. Use this layout to compare the converted model with the original, or to use it as a language model.

Both layouts compute the same logits as the Hugging Face model (exactly, in fp32).

## Converting from the command line

```bash
mammoth_import_hf \
    --model google/gemma-3-270m \
    --output models/gemma3/model
```

`--model` is a Hugging Face Hub id or a local directory with `config.json`, the weights and `tokenizer.json`. Hub models are downloaded first; gated models such as Gemma3 need you to accept the license on the Hub and log in (`hf auth login`). Use `--revision` to pick a branch, tag or commit.

`--output` is a checkpoint path prefix, like `save_model` in a training config. The command above writes:

```
models/gemma3/
├── model_step_0_frame.pt          # model options, vocabularies and task layout
├── model_step_0_<component>.pt    # one file per component (embeddings, layer stacks, output projection)
└── converted_vocab.json           # the model's tokenizer, for src_vocab / tgt_vocab in the training config
```

`converted_vocab.json` is the original `tokenizer.json`, changed so that Mammoth finds the model's start and end markers. Mammoth starts every sentence with the token named `<s>` and ends it with `</s>`, and pads with `<pad>`. One side effect for every model: the literal text `<s>` or `</s>` in your data is read as a marker, as with every Mammoth tokenizer.

For Gemma3:

- Tokens that have no row in the embedding matrix are removed (Gemma3's tokenizer has an extra image token).
- The names of Gemma3's start and end markers are swapped with the names Mammoth looks for. In Gemma3 the markers are `<bos>` (id 2) and `<eos>` (id 1), while `<s>` (id 203) and `</s>` (id 212) are ordinary text tokens. The converter exchanges the names 2 ↔ 203 and 1 ↔ 212, so Mammoth uses Gemma3's real markers. Token ids and embeddings do not change.

For Qwen3.5, which has an end marker (`<|endoftext|>`) but no start marker:

- `<|endoftext|>` (id 248044) is renamed `</s>`, so Mammoth ends sentences with Qwen's own marker.
- `<s>`, `<pad>` and `<unk>` are given embedding rows that no Qwen token uses (the embedding has 248,320 rows, the tokenizer 248,077 tokens, counting those only `tokenizer_config.json` lists). The converter copies the input embedding of `<|endoftext|>` into the `<s>` row, so every sentence starts the way Qwen saw documents start in pretraining: right after `<|endoftext|>`.
- The remaining unused rows get placeholder names, so the vocabulary has exactly one entry per embedding row.

### Options

| Option | Default | Meaning |
|---|---|---|
| `--decoder-only` | off | Build the decoder-only layout instead of encoder-decoder. |
| `--dtype` | `bf16` | `bf16` or `fp32`. Use `fp32` to compare logits exactly with the Hugging Face model. |
| `--task-id` | `<src-lang>-<tgt-lang>` (`<lang>-lm` with `--decoder-only`) | Task id in the checkpoint. |
| `--decoder-group` | `gemma3_dec`, `qwen3_5_dec` | `dec_sharing_group` id of the converted decoder. |
| `--weight` | `1.0` | Task weight for weighted sampling. |
| `--src-lang`, `--tgt-lang` | `gemma3`, `qwen3_5` | Language tags (encoder-decoder only). The target language owns the converted weights. |
| `--encoder-group` | `fake_enc` | `enc_sharing_group` id of the new encoder (encoder-decoder only). |
| `--enc-layers` | `1` | Number of layers of the new encoder (encoder-decoder only). |
| `--enc-model-dim` | `64` | Hidden size of the new encoder (encoder-decoder only). It can differ from the decoder's hidden size. |
| `--lang` | `gemma3`, `qwen3_5` | Language tag (decoder-only only). |

An option that does not belong to the chosen layout, such as `--lang` without `--decoder-only`, is an error. The full list is in the [`mammoth_import_hf` reference](options/import_hf.rst).

The new encoder starts from random weights, so a bigger encoder (`--enc-layers`, `--enc-model-dim`) has more to learn during fine-tuning. Choose the task id, language tags and group ids to match the training config you will fine-tune with: the checkpoint stores them, and the tasks in your config refer to them.

Example: an English-to-Spanish task with an 8-layer encoder:

```bash
mammoth_import_hf \
    --model google/gemma-3-270m \
    --output models/gemma3_eng-spa/model \
    --task-id eng-spa \
    --src-lang eng --tgt-lang spa \
    --encoder-group eng --decoder-group spa \
    --enc-layers 8 --enc-model-dim 640
```

## Converting from Python

```python
from mammoth.hf_integration.from_hf import convert_hf_to_mammoth

model, hf_model, task_queue_manager = convert_hf_to_mammoth(
    "google/gemma-3-270m",
    "models/gemma3_eng-spa/model",
    task_id="eng-spa",
    src_lang="eng",
    tgt_lang="spa",
    encoder_group="eng",
    decoder_group="spa",
    enc_layers=8,
    enc_model_dim=640,
)
```

The keyword arguments are the command-line options with `_` instead of `-`; `decoder_only=True` selects the decoder-only layout. Pass `None` as the output path to convert in memory without saving. The function returns the Mammoth model, the Hugging Face model it was converted from, and the task queue manager, which you need to run the Mammoth model (see below). `SUPPORTED_MODEL_TYPES` lists the model types.

## Checking a conversion

Convert in fp32 and compare the logits of both models on the same input:

```python
import torch
from transformers import AutoTokenizer
from mammoth.hf_integration.from_hf import convert_hf_to_mammoth

model_dir = "path/to/gemma3_270m"  # or a Hub id
model, hf_model, tqm = convert_hf_to_mammoth(model_dir, None, dtype="fp32")

ids = AutoTokenizer.from_pretrained(model_dir)("The quick brown fox", return_tensors="pt")["input_ids"]
metadata = tqm.get_my_tasks()[0].get_serializable_metadata()

# The encoder input does not matter: its contribution is zero.
src = torch.randint(0, 100, (1, 4))
src_mask = torch.ones(1, 4).bool()

with torch.no_grad():
    hf_logits = hf_model(input_ids=ids).logits
    logits, _ = model(src, ids, src_mask, metadata=metadata)

torch.testing.assert_close(logits, hf_logits, atol=1e-4, rtol=1e-4)
```

For a decoder-only conversion (`decoder_only=True`), pass `None` for `src` and `src_mask`.

In bf16 (the default) the logits differ slightly by rounding, so compare them with a looser tolerance or compare the predicted tokens. The tests `mammoth/tests/test_hf_to_mammoth_api.py`, `test_gemma3_native_conversion.py` and `test_gemma3_decoder_only_conversion.py` run this check against a local Gemma3-270M checkpoint.

## Fine-tuning the converted model

Point `train_from` at the converted checkpoint, and use `converted_vocab.json` as the vocabulary of the converted languages:

```yaml
train_from: models/gemma3_eng-spa/model_step_0_frame.pt
reset_optim: all          # the converter saves a placeholder optimizer; start a fresh one
enc_layers: [8]           # required; equal to --enc-layers
dec_layers: [18]          # required; Gemma3-270M has 18 layers
src_vocab:
  eng: models/gemma3_eng-spa/converted_vocab.json
tgt_vocab:
  spa: models/gemma3_eng-spa/converted_vocab.json
tasks:
  eng-spa:
    src_tgt: eng-spa
    enc_sharing_group: [eng]
    dec_sharing_group: [spa]
    # ... data paths, weight, node_gpu
```

With `train_from`, the model is rebuilt from the options saved in the checkpoint, so the other model options in the config (dimensions, heads, sliding window, RoPE, dropout) are ignored: choose the encoder size when you convert. `enc_layers` and `dec_layers` are the exception: the task setup needs them before the checkpoint is loaded. The tokenizer saved in the checkpoint is used; `src_vocab` and `tgt_vocab` still need an entry for each language. Complete examples are `mammoth/hf_integration/from_hf/gemma3/train.yaml` and `mammoth/hf_integration/from_hf/qwen3_5/train.yaml`. To keep the pretrained decoder fixed while the new encoder and cross-attention learn, see [Freezing Components](freezing_components.md).

## How the conversion works

The converter reads the Hugging Face config, builds a Mammoth model with matching options (layer count, hidden size, heads, key/value heads, feed-forward size, norm epsilon, RoPE bases, sliding window), and then copies the weights module by module: each Mammoth module is paired with its Hugging Face counterpart and its weight is copied directly. There is no table of weight names to get wrong.

A few Gemma3 details need care:

- Gemma3's RMSNorm multiplies by `1 + weight`; Mammoth's multiplies by `weight`. The converter stores `weight + 1`, which gives the same result.
- Every norm uses the epsilon from the Hugging Face config. A different epsilon changes the outputs a lot, even with identical weights.
- The Mammoth model is built in the same dtype as the loaded Hugging Face weights, so no weight is rounded while it is copied.

Qwen3.5 is a hybrid model, and Mammoth has the extra pieces it needs:

- Three of every four layers use *linear attention* (Gated DeltaNet) instead of self-attention. Instead of looking back at every earlier token, such a layer keeps a fixed-size memory per head and updates it token by token. Every fourth layer uses normal self-attention.
- The self-attention layers multiply their output by a learned gate, and apply RoPE to only the first quarter of each head (64 of 256 dimensions).
- All norms are `1 + weight` norms, loaded as `weight + 1` like Gemma3's, except the norm inside the linear-attention layers, which uses its weight as is.
- Input and output embeddings are shared in Qwen3.5. Mammoth keeps two copies, which can diverge during fine-tuning.

On a GPU, linear attention is fast only with the [`flash-linear-attention`](https://github.com/fla-org/flash-linear-attention) package installed. Without it, Mammoth falls back to a pure PyTorch version, which gives the same results but is much slower, and warns about it. A converted Qwen3.5 model cannot yet be exported to Hugging Face or LiteRT.

Background and design decisions for developers: `docs/dev/gemma3_conversion.md`, `docs/dev/qwen3_5_conversion.md`.

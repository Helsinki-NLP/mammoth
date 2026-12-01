# Exporting to Hugging Face

We provide scripts to convert Mammoth pre-trained models to Hugging Face Model Hub compatible format, so users can download Mammoth models from Model Hub for inference without setting up Mammoth.

**This guide covers:** model conversion → pushing to Hub → running inference → downloading locally.

## How We Convert the Model

Mammoth's transformer is built from plain `torch.nn` modules (the native PyTorch backend in `mammoth/modules/transformer/`). The converter loads the sharded checkpoint, assembles the weights for one task (source embeddings, encoder and decoder stacks, target embeddings, output projection), and writes them as a `MammothForConditionalGeneration` Hugging Face model (`PreTrainedModel` + `GenerationMixin`).

The model code is shipped inside the artifact, so users can run it with `trust_remote_code=True` and do not need Mammoth installed. `native_transformer.py` is a self-contained copy of `mammoth/modules/transformer/*.py` that depends only on `torch`; `modeling_mammoth.py` and `configuration_mammoth.py` wrap it in the Hugging Face interface.

Mammoth uses **separate source and target vocabularies**, so each artifact contains two tokenizers. Always encode inputs with `src_tokenizer` and decode outputs with `tgt_tokenizer`; decoding with the wrong one produces wrong translation.

## Model Conversion

`mammoth_export_hf` writes one of three formats; the flags are mutually exclusive:

| Flag | Format |
|---|---|
| `--modular` (default) | Every component stored once; a model is assembled per task at load time ([Modular](#modular)) |
| `--standalone` | One standalone Hugging Face model per task ([Single-Task Model](#single-task-model), [Per-Task Standalone](#per-task-standalone)) |
| `--single-artifact` | All tasks in one directory, one weight file per task ([Single Artifact](#single-artifact)) |

`--task` selects one task and only works with `--standalone`.

### Single-Task Model

If the pre-trained Mammoth model has only one task, you can convert it into a standalone NMT model:

```bash
mammoth_export_hf \
  --checkpoint-dir <path> \
  --output-dir <path> \
  --standalone
```

Without `--standalone`, a single-task model is exported in the modular format, like a multi-task one.

By default, the script loads the best checkpoint (`_best_frame.pt`) if one exists; otherwise it falls back to the checkpoint with the highest step number. You can also use `--step` to load a specific checkpoint step.

The output directory will have the following structure:

```
hf_single_task_model/
├── README.md                     # model card: usage guide shown on the Hub repo page
├── config.json                   # model architecture hyperparameters (HF format)
├── configuration_mammoth.py      # custom HF Config class definition for Mammoth
├── generation_config.json        # special token ids (bos/eos/pad/decoder start) for generate()
├── inference.py                  # command-line / Python inference script (see Inference below)
├── model.safetensors             # model weights
├── model_downloader.py           # download script (see Download Models for Local Use below)
├── modeling_mammoth.py           # custom HF Model class (forward pass and generate)
├── native_transformer.py         # vendored: self-contained copy of Mammoth's native transformer modules
├── src_tokenizer/                # source language tokenizer
│   ├── tokenizer_config.json     # tokenizer class and settings
│   └── tokenizer.json            # full vocabulary and tokenization rules
└── tgt_tokenizer/                # target language tokenizer (same structure as above)
    ├── tokenizer_config.json
    └── tokenizer.json
```

### Multi-Task Model

If the pre-trained Mammoth model has more than one task, there are three approaches:

- **Modular** (default) — Every Mammoth component (language embedding, encoder/decoder layer stack, wrapper) is stored once; a model is assembled at load time from the components a task needs, exactly like Mammoth inference does. Shared components are not duplicated, and users can combine components into untrained (zero-shot) directions.
- **Per-task standalone** — Each task is converted as a separate, standalone model.
- **Single artifact** — All tasks are bundled into one artifact; users specify `--task` to select the model for inference. Shared components are copied into every task's weight file.

#### Modular

This is the default format; `--modular` may be given but is not needed:

```bash
mammoth_export_hf \
  --checkpoint-dir <path> \
  --output-dir <path>
```

The output directory will have the following structure:

```
hf_modular/
├── README.md                          # model card: trained tasks and usage
├── config.json                        # manifest: architecture, components, tokenizers, trained tasks
├── configuration_mammoth.py
├── inference.py
├── mammoth_hub.py                     # entry point: assembles a model from components
├── model_downloader.py
├── modeling_mammoth.py
├── native_transformer.py
├── components/                        # each component stored once, whichever tasks share it
│   ├── src_emb__eng.safetensors       # source embedding per language (+ its post-embedding norm)
│   ├── tgt_emb__spa.safetensors       # target embedding per language (+ its post-embedding norm)
│   ├── enc__0__eng.safetensors        # encoder layer stack <index>__<xcoder_id>
│   ├── enc__1__all.safetensors
│   ├── dec__0__spa.safetensors        # decoder layer stack <index>__<xcoder_id>
│   ├── enc_wrapper__eng__all.safetensors   # encoder path: no parameters
│   ├── dec_wrapper__spa__all.safetensors   # decoder path: to_logits
│   └── ...
└── tokenizers/
    ├── src/eng/                       # one tokenizer per side and language
    └── tgt/spa/
```

A model is defined by its source and target language plus one `xcoder_id` per layer stack on each side (the task's `enc_sharing_group` / `dec_sharing_group`):

```python
model = MammothHub.from_pretrained("org/repo", task="eng-spa")           # a trained task
model = MammothHub.from_pretrained("org/repo", src="deu", tgt="fra")     # paths inferred from trained tasks
model = MammothHub.from_pretrained("org/repo", src="deu", tgt="fra",
                                   encoder=["deu", "all"], decoder=["fra", "all"])
MammothHub.list_tasks("org/repo"); MammothHub.list_components("org/repo")
```

Only the components the model needs are downloaded. **Limitation:** the wrapper modules (`to_logits`) are trained per complete encoder/decoder path, so an encoder path and a decoder path can only be used if some trained task used them. Any trained encoder path can be combined with any trained decoder path; a path no task trained (e.g. a new mix of layer stacks) is rejected with an error listing the trained paths. Adapters are not exported.

#### Per-Task Standalone

Each task is converted as a standalone model (same structure as single-task above). By default, the script converts all tasks:

```bash
mammoth_export_hf \
  --checkpoint-dir <path> \
  --output-dir <path> \
  --standalone
```

Each task gets its own subdirectory:

```
hf_multi_task/
├── task1/                        # one subdirectory per task (named by task ID)
│   ├── README.md
│   ├── config.json
│   ├── configuration_mammoth.py
│   ├── generation_config.json
│   ├── inference.py
│   ├── model.safetensors
│   ├── model_downloader.py
│   ├── modeling_mammoth.py
│   ├── native_transformer.py
│   ├── src_tokenizer/
│   │   ├── tokenizer_config.json
│   │   └── tokenizer.json
│   └── tgt_tokenizer/
│       ├── tokenizer_config.json
│       └── tokenizer.json
└── task2/                        # same structure as task1
    └── ...
```

Use the `--task` flag to convert only a specific task. The output still goes into the task's subdirectory (`<output-dir>/eng-spa/`):

```bash
mammoth_export_hf \
  --checkpoint-dir <path> \
  --output-dir <path> \
  --standalone --task eng-spa
```

#### Single Artifact

All submodels are bundled into one artifact:

```bash
mammoth_export_hf \
  --checkpoint-dir <path> \
  --output-dir <path> \
  --single-artifact
```

The output directory will have the following structure:

```
hf_single_artifact/
├── README.md                         # model card: available tasks and usage
├── config.json                       # manifest: per-task architecture config for all tasks
├── configuration_mammoth.py
├── inference.py
├── mammoth_hub.py                    # entry point: routes inference to the correct task
├── model_downloader.py
├── modeling_mammoth.py
├── native_transformer.py
├── bul-eng.safetensors               # weights for bul-eng (one .safetensors per task)
├── bul-eng_src_tokenizer/            # source tokenizer for bul-eng
│   ├── tokenizer_config.json
│   └── tokenizer.json
├── bul-eng_tgt_tokenizer/            # target tokenizer for bul-eng
│   ├── tokenizer_config.json
│   └── tokenizer.json
├── task2.safetensors                 # same pattern repeated for task2
├── task2_src_tokenizer/
├── task2_tgt_tokenizer/
└── ...                               # remaining tasks follow the same pattern
```

## Push the Converted Model to Model Hub

```bash
mammoth_upload \
  --model-dir <path> \
  --repo-id <org/model-name> \
  [--private] \
  [--token YOUR_HF_TOKEN]
```

This script uploads the entire directory, so it works for single-task, multi-task, single-artifact, and modular models alike.

Every converted directory contains a `README.md` model card, generated from its `config.json`. It is the page users see on the Hub: a self-contained guide listing the trained tasks with ready-to-run commands. The converter cannot know the repo id, so the card uses a `<repo_id>` placeholder; `mammoth_upload` fills in `--repo-id` before uploading. Edit the README before pushing if you want to add details such as training data, evaluation scores or a license.

## Inference

This section is for running a converted model. If you have MAMMOTH installed and the original checkpoint, you can translate with `mammoth_translate` directly instead (see the [quickstart](quickstart.md)).

No Mammoth installation is required. Set up a fresh environment with the minimum dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install transformers torch huggingface_hub safetensors
```

Every artifact ships `inference.py`. Download it from the repo (if you have the Mammoth repo, it is at `mammoth/hf_integration/to_hf/inference.py`). `--model-dir` takes a Hub repo id or a local directory:

```bash
hf download <repo_id_on_HF> inference.py --local-dir .
```

### Standalone Model

```bash
python inference.py --model-dir <repo_id_on_HF> --input-file <path>
```

### Single Task from a Multi-Task Artifact

```bash
python inference.py --model-dir <repo_id_on_HF> --task <task-id> --input-file <path>
```

### Model from a Modular Artifact

```bash
python inference.py --model-dir <repo_id_on_HF> --task <task-id> --input-file <path>
python inference.py --model-dir <repo_id_on_HF> --src deu --tgt fra --input-file <path>
python inference.py --model-dir <repo_id_on_HF> --src deu --tgt fra \
  --encoder deu all --decoder fra all --input-file <path>
```

`--encoder` / `--decoder` take one `xcoder_id` per layer stack. If omitted, they are taken from the trained tasks with the same source / target language.

### Additional Parameters

```bash
--device
--num-beams
--max-new-tokens
--sentences
--batch-size
--output-file
```

### Using the Model from Python

The same downloaded `inference.py` works as a module (it must be in the current directory or on `sys.path`), for every artifact type:

```python
from inference import load_model, translate

src_tok, tgt_tok, model = load_model("<repo_id_on_HF>", task="<task-id>")  # omit task for a standalone model
print(translate(src_tok, tgt_tok, model, ["Helsinki is the capital of Finland."]))
```

`load_model` takes the same selections as the command line (`task`, or `src` / `tgt` / `encoder` / `decoder`) and returns a standard `MammothForConditionalGeneration`, so `model.generate()` works as usual.

## Download Models for Local Use

By default, Hugging Face Transformers downloads the model to its cache directory. To download the model to a specific path for repeated use, use `model_downloader.py`, which is also shipped in every artifact. If you have MAMMOTH installed, `mammoth_download` takes the same options and needs no separate download.

Without MAMMOTH, fetch the script first:

```bash
hf download <repo_id_on_HF> model_downloader.py --local-dir .

# Single-task model — download everything
python model_downloader.py --repo-id org/my-model --local-dir ./my_model

# Multi-task single artifact — download everything
python model_downloader.py --repo-id org/my-bundle --local-dir ./my_bundle

# Multi-task single artifact — download ONE task only (saves disk space / bandwidth)
python model_downloader.py --repo-id org/my-bundle --local-dir ./eng_spa --task eng-spa

# Modular artifact — download only the components ONE task is assembled from
python model_downloader.py --repo-id org/my-modular --local-dir ./eng_spa --task eng-spa
```

The downloaded directory contains `inference.py`, so you can run it directly:

```bash
python ./eng_spa/inference.py --model-dir ./eng_spa --task eng-spa
```

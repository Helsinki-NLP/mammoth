#!/usr/bin/env python3
"""Convert a pretrained Hugging Face model into a Mammoth checkpoint.

One entry point for every supported architecture: the model type is read from the model's
``config.json`` and the matching converter is called. Supported model types:
``gemma3``, ``gemma3_text`` (text-only Gemma3, e.g. ``google/gemma-3-270m``) and
``qwen3_5``, ``qwen3_5_text`` (the Qwen3.5 text model, e.g. ``Qwen/Qwen3.5-0.8B-Base``).

Python::

    from mammoth.hf_integration.from_hf import convert_hf_to_mammoth
    mammoth_model, hf_model, task_queue_manager = convert_hf_to_mammoth(
        "google/gemma-3-270m", "models/gemma3/model", src_lang="eng", tgt_lang="fin",
    )

Command line::

    mammoth_import_hf --model google/gemma-3-270m --output models/gemma3/model \\
        --src-lang eng --tgt-lang fin
"""
import argparse
import json
import os

from huggingface_hub import snapshot_download

from mammoth.hf_integration.from_hf.gemma3 import convert_gemma3_decoder_only as gemma3_decoder_only
from mammoth.hf_integration.from_hf.gemma3 import convert_gemma3_native as gemma3_native
from mammoth.hf_integration.from_hf.qwen3_5 import convert_qwen3_5 as qwen3_5

DTYPES = ("bf16", "fp32")

# Options each layout accepts, besides dtype. The same keys as the CLI flags (with _ for -).
ENCODER_DECODER_OPTIONS = (
    "task_id", "encoder_group", "decoder_group", "src_lang", "tgt_lang", "weight",
    "enc_layers", "enc_model_dim",
)
DECODER_ONLY_OPTIONS = ("task_id", "decoder_group", "lang", "weight")

def _convert_gemma3(model_dir, output_path, decoder_only, **kwargs):
    module = gemma3_decoder_only if decoder_only else gemma3_native
    return module.convert(model_dir, output_path, **kwargs)


def _convert_qwen3_5(model_dir, output_path, decoder_only, **kwargs):
    return qwen3_5.convert(model_dir, output_path, decoder_only=decoder_only, **kwargs)


# model_type in config.json -> converter(model_dir, output_path, decoder_only, dtype=..., **options)
CONVERTERS = {
    "gemma3": _convert_gemma3,
    "gemma3_text": _convert_gemma3,
    "qwen3_5": _convert_qwen3_5,
    "qwen3_5_text": _convert_qwen3_5,
}
SUPPORTED_MODEL_TYPES = tuple(sorted(CONVERTERS))


def resolve_model_path(model, revision=None):
    """Return a local directory for ``model``: a local directory as is, or a Hub id downloaded."""
    if os.path.isdir(model):
        return model
    return snapshot_download(repo_id=model, revision=revision)


def read_model_type(model_dir):
    config_path = os.path.join(model_dir, "config.json")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"No config.json in {model_dir}: not a Hugging Face model directory.")
    with open(config_path, encoding="utf-8") as f:
        return json.load(f).get("model_type")


def convert_hf_to_mammoth(model, output_path, *, decoder_only=False, dtype="bf16", revision=None, **options):
    """Convert a Hugging Face model into a Mammoth model, and save it if ``output_path`` is given.

    Args:
        model: Local model directory or Hugging Face Hub id (downloaded if not a directory).
        output_path: Checkpoint path prefix, like ``save_model`` in a training config:
            ``models/gemma3/model`` writes ``models/gemma3/model_step_0_frame.pt`` and the component
            files, plus the tokenizer as ``models/gemma3/converted_vocab.json``.
            ``None`` converts in memory only.
        decoder_only: ``False`` (default) builds an encoder-decoder model: the HF model becomes the
            decoder, plus a small encoder whose cross-attention output is zeroed, so the result
            computes exactly what the HF model computes and can be fine-tuned with ``mammoth_train``
            as a translation task. ``True`` builds a decoder-only model with no encoder and no
            cross-attention.
        dtype: ``"bf16"`` (default) or ``"fp32"``. Use ``fp32`` to compare logits exactly with the
            HF model.
        revision: Hub revision (branch, tag or commit) when ``model`` is a Hub id.
        **options: Task layout. Both layouts: ``task_id``, ``decoder_group``, ``weight``.
            Encoder-decoder: ``src_lang``, ``tgt_lang``, ``encoder_group``, ``enc_layers``,
            ``enc_model_dim``. Decoder-only: ``lang``.

    Returns:
        ``(mammoth_model, hf_model, task_queue_manager)``.
    """
    if dtype not in DTYPES:
        raise ValueError(f"dtype must be one of {DTYPES}, got {dtype!r}")
    allowed = DECODER_ONLY_OPTIONS if decoder_only else ENCODER_DECODER_OPTIONS
    unknown = sorted(set(options) - set(allowed))
    if unknown:
        layout = "decoder-only" if decoder_only else "encoder-decoder"
        raise ValueError(f"Options {unknown} are not valid for a {layout} conversion; valid: {list(allowed)}")

    model_dir = resolve_model_path(model, revision=revision)
    model_type = read_model_type(model_dir)
    if model_type not in CONVERTERS:
        raise ValueError(
            f"Model type {model_type!r} is not supported. Supported model types: {list(SUPPORTED_MODEL_TYPES)}"
        )
    return CONVERTERS[model_type](model_dir, output_path, decoder_only, dtype=dtype, **options)


def get_parser():
    parser = argparse.ArgumentParser(
        prog="mammoth_import_hf",
        description="Convert a pretrained Hugging Face model into a Mammoth checkpoint. "
        f"Supported model types: {', '.join(SUPPORTED_MODEL_TYPES)}.",
    )
    parser.add_argument("--model", required=True, help="Local model directory or Hugging Face Hub id.")
    parser.add_argument(
        "--output", required=True,
        help="Checkpoint path prefix, like save_model in a training config (e.g. models/gemma3/model).",
    )
    parser.add_argument("--revision", default=None, help="Hub revision (branch, tag or commit).")
    parser.add_argument(
        "--decoder-only", action="store_true",
        help="Build a decoder-only model (no encoder). Default: encoder-decoder with a zeroed-out encoder.",
    )
    parser.add_argument("--dtype", default="bf16", choices=DTYPES, help="Model dtype (default: bf16).")

    task = parser.add_argument_group("task layout (both layouts)")
    task.add_argument("--task-id", help="Task id. Default: <src-lang>-<tgt-lang>, or <lang>-lm with --decoder-only.")
    task.add_argument(
        "--decoder-group", help="dec_sharing_group id of the converted decoder. Default: <model>_dec, e.g. gemma3_dec.",
    )
    task.add_argument("--weight", type=float, help="Task weight for weighted sampling. Default: 1.0.")

    enc_dec = parser.add_argument_group("encoder-decoder layout only")
    enc_dec.add_argument("--src-lang", help="Source language tag. Default: the model name, e.g. gemma3.")
    enc_dec.add_argument(
        "--tgt-lang", help="Target language tag (owns the converted weights). Default: the model name, e.g. gemma3.",
    )
    enc_dec.add_argument("--encoder-group", help="enc_sharing_group id of the added encoder. Default: fake_enc.")
    enc_dec.add_argument("--enc-layers", type=int, help="Number of layers of the added encoder. Default: 1.")
    enc_dec.add_argument("--enc-model-dim", type=int, help="Hidden size of the added encoder. Default: 64.")

    dec_only = parser.add_argument_group("decoder-only layout only")
    dec_only.add_argument("--lang", help="Language tag. Default: the model name, e.g. gemma3.")
    return parser


def main(argv=None):
    parser = get_parser()
    args = parser.parse_args(argv)
    allowed = DECODER_ONLY_OPTIONS if args.decoder_only else ENCODER_DECODER_OPTIONS
    all_options = set(ENCODER_DECODER_OPTIONS) | set(DECODER_ONLY_OPTIONS)
    given = {k: getattr(args, k) for k in sorted(all_options) if getattr(args, k) is not None}
    wrong = [k for k in given if k not in allowed]
    if wrong:
        flags = ", ".join("--" + k.replace("_", "-") for k in wrong)
        layout = "--decoder-only" if args.decoder_only else "the encoder-decoder layout (no --decoder-only)"
        parser.error(f"{flags} cannot be used with {layout}")
    convert_hf_to_mammoth(
        args.model, args.output, decoder_only=args.decoder_only, dtype=args.dtype, revision=args.revision, **given,
    )


if __name__ == "__main__":
    main()

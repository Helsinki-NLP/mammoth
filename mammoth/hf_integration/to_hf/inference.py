"""
Inference script for a Mammoth model converted to HuggingFace format.

This file is shipped inside every converted artifact, so it can be fetched
without the mammoth repo:

    hf download <repo_id> inference.py --local-dir .

Install:

    pip install transformers torch huggingface_hub safetensors

Usage (--model-dir takes a HF Hub repo id or a local directory):

    # Single-task model:
    python inference.py --model-dir ./my_model
    python inference.py --model-dir ./my_model --device cuda --num-beams 4

    # Multi-task bundle (--single-artifact):
    python inference.py --model-dir ./bundled_model --task eng-spa

    # Modular repo (--modular): trained task, or any combination of trained paths
    python inference.py --model-dir ./modular_model --task eng-spa
    python inference.py --model-dir ./modular_model --src deu --tgt fra
    python inference.py --model-dir ./modular_model --src deu --tgt fra \
        --encoder deu all --decoder fra all

Use from Python (inference.py must be in the current directory or on sys.path):

    from inference import load_model, translate

    src_tok, tgt_tok, model = load_model("org/my-model")                    # standalone
    src_tok, tgt_tok, model = load_model("org/my-bundle", task="eng-spa")   # multi-task
    src_tok, tgt_tok, model = load_model("org/my-modular", src="deu", tgt="fra",
                                         encoder=["deu", "all"], decoder=["fra", "all"])
    print(translate(src_tok, tgt_tok, model, ["Hello!"], num_beams=4, max_new_tokens=128))

Paragraphs: a segment may hold line breaks, which are translated and kept. In an
--input-file of plain text, one segment per line, write them as \\n (a tab as \\t, a
backslash as \\\\); a .jsonl file holds one {"text": ...} record per segment. The
--output-file is escaped the same way, one translation per line, or JSONL with --jsonl.

load_model returns a standard MammothForConditionalGeneration, so model.generate()
works as usual if you need more control.

Why two tokenizers? Mammoth trains with a separate vocabulary per language.
Source token IDs index into the source vocab; decoder output IDs index into
the target vocab. Using the source tokenizer to decode output produces garbage.

Why `trust_remote_code=True`? Mammoth ships its config and model classes as
sibling .py files in the model directory rather than upstream in
`transformers`. The flag tells HF to import them.
"""

import argparse
import gzip
import json
import os
import re

import torch
from transformers import AutoConfig, AutoModelForSeq2SeqLM, PreTrainedTokenizerFast


DEFAULT_MODEL_DIR = "./converted_model"
# config.json model_type of multi-task repos loaded through MammothHub:
# per-task bundle (--single-artifact) and component repo (--modular).
BUNDLE_MODEL_TYPES = ("mammoth_hub", "mammoth_modular")
DEFAULT_SENTENCES = [
    "Helsinki is the capital of Finland.",
    "Beijing is the capital of China",
]


def _is_bundle(model_dir: str) -> bool:
    """Check if the model directory/repo is a multi-task bundle."""
    config_path = os.path.join(model_dir, "config.json")
    if os.path.isfile(config_path):
        with open(config_path) as f:
            cfg = json.load(f)
        return cfg.get("model_type") in BUNDLE_MODEL_TYPES
    # HF Hub repo id: fetch config.json remotely
    if not os.path.exists(model_dir):
        try:
            from huggingface_hub import hf_hub_download
            _cfg_path = hf_hub_download(model_dir, "config.json")
            with open(_cfg_path) as f:
                cfg = json.load(f)
            return cfg.get("model_type") in BUNDLE_MODEL_TYPES
        except Exception:
            return False
    return False


def load_single(model_dir: str, device: str):
    """Load a single-task converted model."""
    config = AutoConfig.from_pretrained(model_dir, trust_remote_code=True)
    if os.path.isdir(model_dir):
        src_tokenizer = PreTrainedTokenizerFast.from_pretrained(
            os.path.join(model_dir, config.src_tokenizer_dir))
        tgt_tokenizer = PreTrainedTokenizerFast.from_pretrained(
            os.path.join(model_dir, config.tgt_tokenizer_dir))
    else:
        # HF Hub repo id: use subfolder= instead of os.path.join
        src_tokenizer = PreTrainedTokenizerFast.from_pretrained(
            model_dir, subfolder=config.src_tokenizer_dir)
        tgt_tokenizer = PreTrainedTokenizerFast.from_pretrained(
            model_dir, subfolder=config.tgt_tokenizer_dir)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_dir, trust_remote_code=True)
    model.to(device).eval()
    return src_tokenizer, tgt_tokenizer, model


def _load_mammoth_hub(model_id: str):
    """Import MammothHub, bootstrapping from the Hub if neither local copy is available."""
    import importlib.util
    # A local artifact ships its own mammoth_hub.py, matching its format: prefer it, so this
    # script also works when it is not inside the artifact directory.
    _local = os.path.join(model_id, "mammoth_hub.py")
    if os.path.isfile(_local):
        _spec = importlib.util.spec_from_file_location("mammoth_hub", _local)
        _mod = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(_mod)
        return _mod.MammothHub
    try:
        from mammoth_hub import MammothHub  # vendored in the artifact or on sys.path
        return MammothHub
    except ImportError:
        pass
    try:
        from mammoth.hf_integration.to_hf.mammoth_hub import MammothHub  # dev install
        return MammothHub
    except ImportError:
        pass
    # Clean environment: fetch mammoth_hub.py directly from the Hub repo
    from huggingface_hub import hf_hub_download
    _path = hf_hub_download(model_id, "mammoth_hub.py")
    _spec = importlib.util.spec_from_file_location("mammoth_hub", _path)
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    return _mod.MammothHub


def load_bundle(model_dir: str, task: str | None, device: str, **components):
    """Load a model from a multi-task repo: a trained task, or (modular repos)
    a src/tgt/encoder/decoder combination."""
    MammothHub = _load_mammoth_hub(model_dir)
    model = MammothHub.from_pretrained(model_dir, task=task, device=device, **components)
    return model.src_tokenizer, model.tgt_tokenizer, model


def load_model(model_dir: str, task: str | None = None, src: str | None = None,
               tgt: str | None = None, encoder: list[str] | None = None,
               decoder: list[str] | None = None, device: str = "cpu"):
    """Load any Mammoth HF repo (standalone, single-artifact or modular).

    Returns (src_tokenizer, tgt_tokenizer, model). Multi-task repos need `task`,
    or `src` and `tgt` (plus optional `encoder`/`decoder`) for modular repos.
    """
    if not _is_bundle(model_dir):
        return load_single(model_dir, device)
    if not task and not (src and tgt):
        raise ValueError(
            "This is a multi-task repo: specify a task (e.g. eng-spa), "
            "or a source and target language for a modular repo.")
    return load_bundle(model_dir, task, device, src=src, tgt=tgt,
                       encoder=encoder, decoder=decoder)


# Corpus conventions, kept identical to mammoth/inputters/corpus_io.py (this file runs
# without the mammoth package): a plain-text segment fits on one line, so line breaks,
# tabs and backslashes inside it are escaped; JSONL keeps the "text" value as is.
_UNESCAPES = {"n": "\n", "t": "\t", "\\": "\\"}
_ESCAPES = {"\n": "\\n", "\t": "\\t", "\\": "\\\\"}


def unescape_text(text: str) -> str:
    """\\n -> line break, \\t -> tab, \\\\ -> backslash, in one pass; other backslashes stay."""
    return re.sub(r"\\([nt\\])", lambda m: _UNESCAPES[m.group(1)], text)


def escape_text(text: str) -> str:
    """Inverse of unescape_text: the text on one line."""
    return re.sub(r"[\n\t\\]", lambda m: _ESCAPES[m.group(0)], text)


def _is_jsonl(path: str) -> bool:
    return path.lower().endswith((".jsonl", ".jsonl.gz"))


def read_inputs(path: str) -> list[str]:
    """Segments of a plain-text (unescaped) or .jsonl ("text" values) file, optionally .gz."""
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        if _is_jsonl(path):
            return [json.loads(line)["text"] for line in f]
        return [unescape_text(line.rstrip("\r\n")) for line in f]


def format_output_line(text: str, jsonl: bool) -> str:
    if jsonl:
        return json.dumps({"text": text}, ensure_ascii=False) + "\n"
    return escape_text(text) + "\n"


@torch.inference_mode()
def translate(src_tokenizer, tgt_tokenizer, model, sentences: list[str],
              num_beams: int = 4, max_new_tokens: int = 128) -> list[str]:
    inputs = src_tokenizer(sentences, return_tensors="pt", padding=True).to(model.device)
    inputs.pop("token_type_ids", None)

    gen_kwargs = dict(num_beams=num_beams, max_new_tokens=max_new_tokens)
    if num_beams > 1:
        gen_kwargs["early_stopping"] = True
    output_ids = model.generate(**inputs, **gen_kwargs)
    # Strip only the outer whitespace: line breaks inside a translation are kept.
    return [h.strip() for h in tgt_tokenizer.batch_decode(output_ids, skip_special_tokens=True)]


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR,
                        help="Path to the converted model directory or a HF Hub repo id")
    parser.add_argument("--task", default=None,
                        help="Task name for multi-task bundles (e.g. eng-spa). "
                             "Ignored for single-task models.")
    parser.add_argument("--src", default=None,
                        help="Modular repos: source language (alternative to --task)")
    parser.add_argument("--tgt", default=None,
                        help="Modular repos: target language (alternative to --task)")
    parser.add_argument("--encoder", nargs="+", default=None,
                        help="Modular repos: encoder xcoder_id per layer stack, e.g. eng all")
    parser.add_argument("--decoder", nargs="+", default=None,
                        help="Modular repos: decoder xcoder_id per layer stack, e.g. spa all")
    parser.add_argument("--device", default="cpu", help="cpu / cuda / mps")
    parser.add_argument("--num-beams", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--sentences", nargs="+", default=None,
                        help="Sentences to translate (default: built-in examples)")
    parser.add_argument("--input-file", default=None,
                        help="Plain-text file with one segment per line (line breaks inside written "
                             "as \\n), or a .jsonl file of {\"text\": ...} records; .gz is read as gzip")
    parser.add_argument("--batch-size", type=int, default=32,
                        help="Number of sentences per batch (default: 32)")
    parser.add_argument("--output-file", default=None,
                        help="Path to write translations, one per line with line breaks escaped as "
                             "\\n (or JSONL with --jsonl); defaults to stdout")
    parser.add_argument("--jsonl", action="store_true",
                        help="Write the --output-file as JSONL {\"text\": ...} records, keeping line breaks")
    args = parser.parse_args(argv)

    if args.input_file:
        # Empty segments are not translated and give empty lines, so the output stays aligned.
        sentences = read_inputs(args.input_file)
    else:
        sentences = args.sentences or DEFAULT_SENTENCES

    try:
        src_tokenizer, tgt_tokenizer, model = load_model(
            args.model_dir, task=args.task, src=args.src, tgt=args.tgt,
            encoder=args.encoder, decoder=args.decoder, device=args.device)
    except ValueError as e:
        parser.error(str(e))

    out = open(args.output_file, "w", encoding="utf-8") if args.output_file else None
    try:
        for i in range(0, len(sentences), args.batch_size):
            batch = sentences[i : i + args.batch_size]
            todo = [s for s in batch if s.strip()]
            translated = iter(translate(
                src_tokenizer=src_tokenizer,
                tgt_tokenizer=tgt_tokenizer,
                model=model,
                sentences=todo,
                num_beams=args.num_beams,
                max_new_tokens=args.max_new_tokens,
            ) if todo else [])
            translations = [next(translated) if s.strip() else "" for s in batch]
            for src, hyp in zip(batch, translations):
                if out:
                    out.write(format_output_line(hyp, args.jsonl))
                else:
                    print(f"SRC: {src}")
                    print(f"HYP: {hyp}")
                    print("-" * 60)
    finally:
        if out:
            out.close()


if __name__ == "__main__":
    main()

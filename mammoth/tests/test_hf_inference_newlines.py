"""The shipped HF inference.py and paragraph-level text (issue MARMoT#32).

inference.py runs without the mammoth package, so it carries its own copy of the corpus
conventions of mammoth/inputters/corpus_io.py; these tests check both give the same result.
"""

import importlib.util
import json
from pathlib import Path

import pytest

from mammoth.inputters.corpus_io import escape_text, open_corpus_lines, unescape_text

INFERENCE_PY = Path(__file__).parents[1] / "hf_integration" / "to_hf" / "inference.py"
TEXTS = ["plain", "a.\n\nb.", "tab\there", "back\\slash", "lit\\n", "\\\\n", "trail\\"]


@pytest.fixture(scope="module")
def inference():
    spec = importlib.util.spec_from_file_location("shipped_inference", INFERENCE_PY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("text", TEXTS)
def test_escaping_matches_mammoth(inference, text):
    assert inference.escape_text(text) == escape_text(text)
    assert inference.unescape_text(escape_text(text)) == text
    assert inference.unescape_text(text) == unescape_text(text)


@pytest.mark.parametrize("name", ["in.txt", "in.jsonl"])
def test_read_inputs_matches_mammoth_reader(inference, tmp_path, name):
    path = tmp_path / name
    if name.endswith(".jsonl"):
        path.write_text("".join(json.dumps({"text": t, "id": i}) + "\n" for i, t in enumerate(TEXTS)),
                        encoding="utf-8")
    else:
        path.write_text("".join(escape_text(t) + "\r\n" for t in TEXTS), encoding="utf-8")
    assert inference.read_inputs(str(path)) == list(open_corpus_lines(path)) == TEXTS


@pytest.fixture
def echo(inference, monkeypatch):
    """main() with the model replaced by an echo, so only reading and writing are tested."""
    seen = []
    monkeypatch.setattr(inference, "load_model", lambda *a, **k: (None, None, None))

    def translate(src_tokenizer, tgt_tokenizer, model, sentences, **kwargs):
        seen.extend(sentences)
        return list(sentences)
    monkeypatch.setattr(inference, "translate", translate)
    return seen


def test_main_file_round_trip_plain_text(inference, echo, tmp_path):
    src, out = tmp_path / "in.txt", tmp_path / "out.txt"
    src.write_text("a.\\n\\nb.\nback\\\\slash\n", encoding="utf-8")
    inference.main(["--model-dir", "unused", "--input-file", str(src), "--output-file", str(out)])
    assert echo == ["a.\n\nb.", "back\\slash"]
    assert out.read_text(encoding="utf-8") == src.read_text(encoding="utf-8")


def test_main_jsonl_output(inference, echo, tmp_path):
    src, out = tmp_path / "in.jsonl", tmp_path / "out.jsonl"
    src.write_text('{"text": "a.\\n\\nb."}\n', encoding="utf-8")
    inference.main(["--model-dir", "unused", "--input-file", str(src), "--output-file", str(out), "--jsonl"])
    assert echo == ["a.\n\nb."]
    assert out.read_text(encoding="utf-8") == '{"text": "a.\\n\\nb."}\n'


def test_translate_keeps_inner_newlines(inference, monkeypatch):
    """translate() strips only the outer whitespace (old models end with a line-ending token)."""
    import torch

    class Model:
        device = "cpu"

        def generate(self, **kwargs):
            return torch.zeros((1, 2), dtype=torch.long)

    class SrcTok:
        def __call__(self, sentences, **kwargs):
            class Enc(dict):
                def to(self, device):
                    return self
            return Enc(input_ids=torch.zeros((len(sentences), 2), dtype=torch.long))

    class TgtTok:
        def batch_decode(self, ids, **kwargs):
            return [" x.\n\ny \n"]

    assert inference.translate(SrcTok(), TgtTok(), Model(), ["a.\n\nb."]) == ["x.\n\ny"]

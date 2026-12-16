"""
Tests for the public HF -> Mammoth conversion API
(mammoth.hf_integration.from_hf.convert_hf_to_mammoth, in from_hf/import_hf.py, and its CLI, mammoth_import_hf).

The fast tests replace the per-architecture converters with stubs and check dispatch, argument
routing and error messages. The end-to-end tests run the real Gemma3-270M conversion and are
skipped when the checkpoint is not available locally.
"""
import json
import os

import pytest
import torch

from mammoth.hf_integration.from_hf import import_hf as api

HF_MODEL_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../../hf_models/gemma3_270m")
)
HAS_GEMMA3 = os.path.exists(os.path.join(HF_MODEL_PATH, "model.safetensors"))


def write_config(tmp_path, model_type):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": model_type}))
    return str(tmp_path)


@pytest.fixture
def stub_converters(monkeypatch):
    """Replace both Gemma3 converters with stubs that record the call."""
    calls = []

    def make_stub(name):
        def stub(hf_model_path, save_path=None, **kwargs):
            calls.append((name, hf_model_path, save_path, kwargs))
            return "mammoth_model", "hf_model", "tqm"
        return stub

    monkeypatch.setattr(api.gemma3_native, "convert", make_stub("encoder_decoder"))
    monkeypatch.setattr(api.gemma3_decoder_only, "convert", make_stub("decoder_only"))
    return calls


# --- model resolution ---------------------------------------------------------------------------

def test_local_directory_is_used_as_is(tmp_path):
    assert api.resolve_model_path(str(tmp_path)) == str(tmp_path)


def test_hub_id_is_downloaded(monkeypatch, tmp_path):
    seen = {}

    def fake_snapshot_download(repo_id, revision=None):
        seen["repo_id"], seen["revision"] = repo_id, revision
        return str(tmp_path)

    monkeypatch.setattr(api, "snapshot_download", fake_snapshot_download)
    assert api.resolve_model_path("google/gemma-3-270m", revision="main") == str(tmp_path)
    assert seen == {"repo_id": "google/gemma-3-270m", "revision": "main"}


# --- dispatch -----------------------------------------------------------------------------------

@pytest.mark.parametrize("model_type", ["gemma3", "gemma3_text"])
def test_gemma3_dispatches_to_encoder_decoder_by_default(tmp_path, stub_converters, model_type):
    path = write_config(tmp_path, model_type)
    result = api.convert_hf_to_mammoth(path, "out/model", dtype="fp32", src_lang="eng", tgt_lang="fin")

    assert result == ("mammoth_model", "hf_model", "tqm")
    assert stub_converters == [
        ("encoder_decoder", path, "out/model", {"dtype": "fp32", "src_lang": "eng", "tgt_lang": "fin"}),
    ]


def test_gemma3_decoder_only(tmp_path, stub_converters):
    path = write_config(tmp_path, "gemma3_text")
    api.convert_hf_to_mammoth(path, None, decoder_only=True, lang="fin")
    assert stub_converters == [("decoder_only", path, None, {"dtype": "bf16", "lang": "fin"})]


@pytest.mark.parametrize("model_type", ["qwen3_5", "qwen3_5_text"])
@pytest.mark.parametrize("decoder_only", [False, True])
def test_qwen3_5_dispatch(tmp_path, monkeypatch, model_type, decoder_only):
    calls = []

    def stub(hf_model_path, save_path=None, **kwargs):
        calls.append((hf_model_path, save_path, kwargs))
        return "mammoth_model", "hf_model", "tqm"

    monkeypatch.setattr(api.qwen3_5, "convert", stub)
    path = write_config(tmp_path, model_type)
    api.convert_hf_to_mammoth(path, "out/model", decoder_only=decoder_only, task_id="t")
    assert calls == [(path, "out/model", {"dtype": "bf16", "task_id": "t", "decoder_only": decoder_only})]


def test_unsupported_model_type_lists_supported_ones(tmp_path):
    path = write_config(tmp_path, "bert")
    with pytest.raises(ValueError, match="bert") as excinfo:
        api.convert_hf_to_mammoth(path, None)
    assert "gemma3" in str(excinfo.value)


def test_missing_config_json(tmp_path):
    with pytest.raises(FileNotFoundError, match="config.json"):
        api.convert_hf_to_mammoth(str(tmp_path), None)


@pytest.mark.parametrize(
    "decoder_only, bad_kwarg",
    [(False, "lang"), (True, "src_lang"), (True, "enc_layers"), (False, "not_an_option")],
)
def test_option_not_valid_for_layout_is_rejected(tmp_path, stub_converters, decoder_only, bad_kwarg):
    path = write_config(tmp_path, "gemma3_text")
    with pytest.raises(ValueError, match=bad_kwarg):
        api.convert_hf_to_mammoth(path, None, decoder_only=decoder_only, **{bad_kwarg: "x"})
    assert stub_converters == []


# --- CLI ----------------------------------------------------------------------------------------

def test_cli_passes_only_given_options(tmp_path, stub_converters):
    path = write_config(tmp_path, "gemma3_text")
    api.main([
        "--model", path, "--output", "out/model", "--dtype", "fp32",
        "--src-lang", "eng", "--tgt-lang", "fin", "--enc-layers", "2",
    ])
    assert stub_converters == [
        ("encoder_decoder", path, "out/model",
         {"dtype": "fp32", "src_lang": "eng", "tgt_lang": "fin", "enc_layers": 2}),
    ]


def test_cli_decoder_only(tmp_path, stub_converters):
    path = write_config(tmp_path, "gemma3_text")
    api.main(["--model", path, "--output", "out/model", "--decoder-only", "--lang", "fin"])
    assert stub_converters == [("decoder_only", path, "out/model", {"dtype": "bf16", "lang": "fin"})]


def test_cli_rejects_flag_for_wrong_layout(tmp_path, stub_converters):
    path = write_config(tmp_path, "gemma3_text")
    with pytest.raises(SystemExit):
        api.main(["--model", path, "--output", "out/model", "--lang", "fin"])
    assert stub_converters == []


# --- end to end (real Gemma3-270M) --------------------------------------------------------------

@pytest.mark.skipif(not HAS_GEMMA3, reason=f"gemma3_270m checkpoint not found at {HF_MODEL_PATH}")
@pytest.mark.parametrize("decoder_only", [False, True])
def test_gemma3_end_to_end_saves_checkpoint_and_tokenizer(tmp_path, decoder_only):
    from transformers import AutoTokenizer

    save_path = str(tmp_path / "gemma3")
    mammoth_model, hf_model, tqm = api.convert_hf_to_mammoth(
        HF_MODEL_PATH, save_path, decoder_only=decoder_only, dtype="fp32",
    )

    assert os.path.exists(save_path + "_step_0_frame.pt")
    assert os.path.exists(tmp_path / "converted_vocab.json")

    tok = AutoTokenizer.from_pretrained(HF_MODEL_PATH, local_files_only=True)
    ids = tok("The quick brown fox jumps over the lazy dog.", return_tensors="pt")["input_ids"]
    metadata = tqm.get_my_tasks()[0].get_serializable_metadata()
    if decoder_only:
        src, src_mask = None, None
    else:
        src, src_mask = torch.randint(0, 100, (1, 4)), torch.ones(1, 4).bool()
    with torch.no_grad():
        hf_logits = hf_model(input_ids=ids).logits
        mammoth_logits, _ = mammoth_model(src, ids, src_mask, metadata=metadata)
    torch.testing.assert_close(mammoth_logits, hf_logits, atol=1e-4, rtol=1e-4)

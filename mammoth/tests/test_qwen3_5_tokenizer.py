"""
The tokenizer the Qwen3.5 converter saves (converted_vocab.json) must give Mammoth usable markers.

Qwen3.5 has no <s>, </s>, <pad> or <unk>: its only marker is <|endoftext|> (end of document, also used
as padding), and it has no start marker. Mammoth needs four distinct names (HFTokenizerVocab.specials),
and padding must differ from the end marker (padding is ignored in the loss). The converter:
- renames <|endoftext|> to </s> (EOS keeps Qwen's id),
- adds the tokens that only tokenizer_config.json lists (added_tokens_decoder: audio, TTS, and on older
  Hub versions <think>/<tool_response>), so Mammoth reads them as HF does and keeps their rows,
- gives <s>, <pad>, <unk> embedding rows that no Qwen token uses (the converter copies the
  <|endoftext|> input embedding into the <s> row, so the model sees the same start as in pretraining),
- names the remaining unused rows, so the vocabulary covers every embedding row.

The Hub tokenizer has changed over time (newer versions add tokens to tokenizer.json and set eos_token to
<|im_end|>), so the checks below ask the HF tokenizer instead of hardcoding its size or EOS.

The tests against the real tokenizer are skipped if the checkpoint isn't available locally; the ones with a
small made-up tokenizer always run.
"""
import json
import os

import pytest

HF_MODEL_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../../hf_models/qwen3_5_0_8b_base")
)
VOCAB_SIZE = 248320  # embedding rows (text_config.vocab_size)
ENDOFTEXT = 248044

needs_qwen = pytest.mark.skipif(
    not os.path.exists(os.path.join(HF_MODEL_PATH, "tokenizer.json")),
    reason=f"Qwen3.5-0.8B-Base tokenizer not found at {HF_MODEL_PATH}",
)


@pytest.fixture(scope="module")
def prepared():
    from mammoth.hf_integration.from_hf.qwen3_5.tokenizer import prepare_tokenizer
    return prepare_tokenizer(HF_MODEL_PATH, VOCAB_SIZE)


@pytest.fixture(scope="module")
def vocab(prepared):
    from mammoth.inputters.vocab import HFTokenizerVocab
    return HFTokenizerVocab(tokenizer_path=prepared.path, tag="deu")


@pytest.fixture(scope="module")
def hf_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(HF_MODEL_PATH, local_files_only=True)


@needs_qwen
def test_markers(prepared, vocab, hf_tokenizer):
    from mammoth.constants import DefaultTokens

    specials = vocab.specials
    # EOS is <|endoftext|> (end of document), whatever the Hub version names as eos_token.
    assert specials[DefaultTokens.EOS] == hf_tokenizer.convert_tokens_to_ids("<|endoftext|>") == ENDOFTEXT
    bos, pad, unk = specials[DefaultTokens.BOS], specials[DefaultTokens.PAD], specials[DefaultTokens.UNK]
    assert len({bos, pad, unk, ENDOFTEXT}) == 4
    hf_ids = set(hf_tokenizer.get_vocab().values())  # includes tokenizer_config.json's added tokens
    for token_id in (bos, pad, unk):
        assert token_id < VOCAB_SIZE
        assert token_id not in hf_ids, "markers must use rows no Qwen token uses"
    assert (prepared.bos_id, prepared.eos_id, prepared.pad_id, prepared.unk_id) == (bos, ENDOFTEXT, pad, unk)


@needs_qwen
def test_vocabulary_covers_every_embedding_row(prepared):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(prepared.path)
    assert tok.get_vocab_size() == VOCAB_SIZE
    assert sorted(tok.get_vocab().values()) == list(range(VOCAB_SIZE))


@needs_qwen
def test_markers_are_special(prepared):
    with open(prepared.path, encoding="utf-8") as f:
        added = {t["id"]: t for t in json.load(f)["added_tokens"]}
    for token_id, name in [(prepared.bos_id, "<s>"), (prepared.eos_id, "</s>"),
                           (prepared.pad_id, "<pad>"), (prepared.unk_id, "<unk>")]:
        assert (added[token_id]["content"], added[token_id]["special"]) == (name, True)


@needs_qwen
@pytest.mark.parametrize("text", [
    "Das ist ein kurzer Satz Nummer 1.", "The quick brown fox.", "2 + 2 = 4", "日本語",
    # Tokens that only tokenizer_config.json lists on some Hub versions: one token each, as in HF.
    "<think>Hallo</think>", "<|audio_start|><tts_pad><|audio_end|>",
])
def test_text_encodes_to_the_same_ids(prepared, hf_tokenizer, text):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(prepared.path)
    assert tok.encode(text).ids == hf_tokenizer(text)["input_ids"]
    assert tok.decode(tok.encode(text).ids, skip_special_tokens=False) == text


@needs_qwen
def test_mammoth_numericalized_target(prepared, vocab, hf_tokenizer):
    """What training feeds the decoder: tokens looked up by name, edges stripped, BOS/EOS added."""
    from mammoth.constants import DefaultTokens

    text = "Das ist ein kurzer Satz Nummer 1."
    ids = [vocab.tokenizer.token_to_id(t) for t in vocab.tokenize(text)]
    strip = {vocab.tokenizer.token_to_id(t) for t in ["<s>", "</s>", "<bos>", "<eos>"]} - {None}
    while ids and ids[0] in strip:
        ids = ids[1:]
    while ids and ids[-1] in strip:
        ids = ids[:-1]
    target = [vocab.specials[DefaultTokens.BOS], *ids, vocab.specials[DefaultTokens.EOS]]

    body = hf_tokenizer(text, add_special_tokens=False)["input_ids"]
    assert target == [prepared.bos_id, *body, ENDOFTEXT]


# --- A small made-up Qwen-style tokenizer: no checkpoint needed ---------------------------------

def _write_fake_model(tmp_path, config_tokens, base_added=None):
    """tokenizer.json with ids 0-2 plus <|endoftext|>=3; tokenizer_config.json with config_tokens."""
    added = [{"id": 3, "content": "<|endoftext|>", "single_word": False, "lstrip": False, "rstrip": False,
              "normalized": False, "special": True}, *(base_added or [])]
    tokenizer = {"added_tokens": added, "model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "c": 2}, "merges": []}}
    (tmp_path / "tokenizer.json").write_text(json.dumps(tokenizer), encoding="utf-8")
    config = {"added_tokens_decoder": {
        str(i): {"content": c, "lstrip": False, "normalized": False, "rstrip": False, "single_word": False,
                 "special": special}
        for i, (c, special) in config_tokens.items()
    }}
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(config), encoding="utf-8")
    return str(tmp_path)


def _added_by_id(prepared):
    with open(prepared.path, encoding="utf-8") as f:
        return {t["id"]: t for t in json.load(f)["added_tokens"]}


def test_markers_skip_ids_only_tokenizer_config_uses(tmp_path):
    """Ids 4 and 5 are free in tokenizer.json but taken in tokenizer_config.json: the markers skip them."""
    from mammoth.hf_integration.from_hf.qwen3_5.tokenizer import prepare_tokenizer

    model = _write_fake_model(tmp_path, {
        3: ("<|endoftext|>", True), 4: ("<|audio_start|>", True), 5: ("<think>", False),
    })
    prepared = prepare_tokenizer(model, vocab_size=10)
    assert (prepared.eos_id, prepared.bos_id, prepared.pad_id, prepared.unk_id) == (3, 6, 7, 8)

    added = _added_by_id(prepared)
    # The config-only tokens are added under their own names and flags, like HF reads them.
    assert (added[4]["content"], added[4]["special"]) == ("<|audio_start|>", True)
    assert (added[5]["content"], added[5]["special"]) == ("<think>", False)
    assert added[3]["content"] == "</s>"
    assert [added[i]["content"] for i in (6, 7, 8)] == ["<s>", "<pad>", "<unk>"]
    assert added[9]["content"] == "<|mammoth_unused_9|>"
    assert sorted(added) == list(range(3, 10))


def test_config_token_already_in_tokenizer_json_is_not_duplicated(tmp_path):
    from mammoth.hf_integration.from_hf.qwen3_5.tokenizer import prepare_tokenizer

    think = {"id": 4, "content": "<think>", "single_word": False, "lstrip": False, "rstrip": False,
             "normalized": False, "special": False}
    model = _write_fake_model(tmp_path, {3: ("<|endoftext|>", True), 4: ("<think>", False)}, base_added=[think])
    prepared = prepare_tokenizer(model, vocab_size=8)
    assert prepared.bos_id == 5
    with open(prepared.path, encoding="utf-8") as f:
        ids = [t["id"] for t in json.load(f)["added_tokens"]]
    assert sorted(ids) == list(range(3, 8))


def test_config_and_tokenizer_json_disagree_is_an_error(tmp_path):
    from mammoth.hf_integration.from_hf.qwen3_5.tokenizer import prepare_tokenizer

    model = _write_fake_model(tmp_path, {3: ("<|im_end|>", True)})
    with pytest.raises(ValueError, match="tokenizer_config.json"):
        prepare_tokenizer(model, vocab_size=8)


def test_marker_name_in_tokenizer_config_is_an_error(tmp_path):
    from mammoth.hf_integration.from_hf.qwen3_5.tokenizer import prepare_tokenizer

    model = _write_fake_model(tmp_path, {3: ("<|endoftext|>", True), 4: ("<s>", True)})
    with pytest.raises(ValueError, match="<s>"):
        prepare_tokenizer(model, vocab_size=8)


def test_missing_tokenizer_config_is_fine(tmp_path):
    from mammoth.hf_integration.from_hf.qwen3_5.tokenizer import prepare_tokenizer

    model = _write_fake_model(tmp_path, {})
    (tmp_path / "tokenizer_config.json").unlink()
    prepared = prepare_tokenizer(model, vocab_size=8)
    assert (prepared.eos_id, prepared.bos_id, prepared.pad_id, prepared.unk_id) == (3, 4, 5, 6)

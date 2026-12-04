"""
The tokenizer the Qwen3.5 converter saves (converted_vocab.json) must give Mammoth usable markers.

Qwen3.5 has no <s>, </s>, <pad> or <unk>: its only marker is <|endoftext|> (end of document, also used
as padding), and it has no start marker. Mammoth needs four distinct names (HFTokenizerVocab.specials),
and padding must differ from the end marker (padding is ignored in the loss). The converter:
- renames <|endoftext|> to </s> (EOS keeps Qwen's id),
- gives <s>, <pad>, <unk> embedding rows that no Qwen token uses (the converter copies the
  <|endoftext|> input embedding into the <s> row, so the model sees the same start as in pretraining),
- names the remaining unused rows, so the vocabulary covers every embedding row.

Skipped if the checkpoint isn't available locally.
"""
import json
import os

import pytest

HF_MODEL_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../../hf_models/qwen3_5_0_8b_base")
)
VOCAB_SIZE = 248320  # embedding rows (text_config.vocab_size)
ENDOFTEXT = 248044
N_TOKENS = 248066  # ids used by Qwen's tokenizer: 0..248065

pytestmark = pytest.mark.skipif(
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


def test_markers(prepared, vocab, hf_tokenizer):
    from mammoth.constants import DefaultTokens

    specials = vocab.specials
    assert specials[DefaultTokens.EOS] == hf_tokenizer.eos_token_id == ENDOFTEXT
    bos, pad, unk = specials[DefaultTokens.BOS], specials[DefaultTokens.PAD], specials[DefaultTokens.UNK]
    assert len({bos, pad, unk, ENDOFTEXT}) == 4
    for token_id in (bos, pad, unk):
        assert N_TOKENS <= token_id < VOCAB_SIZE, "markers must use rows no Qwen token uses"
    assert (prepared.bos_id, prepared.eos_id, prepared.pad_id, prepared.unk_id) == (bos, ENDOFTEXT, pad, unk)


def test_vocabulary_covers_every_embedding_row(prepared):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(prepared.path)
    assert tok.get_vocab_size() == VOCAB_SIZE
    assert sorted(tok.get_vocab().values()) == list(range(VOCAB_SIZE))


def test_markers_are_special(prepared):
    with open(prepared.path, encoding="utf-8") as f:
        added = {t["id"]: t for t in json.load(f)["added_tokens"]}
    for token_id, name in [(prepared.bos_id, "<s>"), (prepared.eos_id, "</s>"),
                           (prepared.pad_id, "<pad>"), (prepared.unk_id, "<unk>")]:
        assert (added[token_id]["content"], added[token_id]["special"]) == (name, True)


@pytest.mark.parametrize("text", ["Das ist ein kurzer Satz Nummer 1.", "The quick brown fox.", "2 + 2 = 4", "日本語"])
def test_text_encodes_to_the_same_ids(prepared, hf_tokenizer, text):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(prepared.path)
    assert tok.encode(text).ids == hf_tokenizer(text)["input_ids"]
    assert tok.decode(tok.encode(text).ids) == text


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

"""
The tokenizer the Gemma3 converters save (converted_vocab.json) must make Mammoth use Gemma3's own
start/end markers. Mammoth finds them by the names "<s>" / "</s>" (HFTokenizerVocab.specials), while
Gemma3 names them "<bos>" (id 2) / "<eos>" (id 1) and uses "<s>" (203) / "</s>" (212) for plain text.
The converter swaps the names 2 <-> 203 and 1 <-> 212; ids and embeddings are unchanged.

Skipped if the real checkpoint isn't available locally.
"""
import json
import os

import pytest

HF_MODEL_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../../hf_models/gemma3_270m")
)
VOCAB_SIZE = 262144

pytestmark = pytest.mark.skipif(
    not os.path.exists(os.path.join(HF_MODEL_PATH, "tokenizer.json")),
    reason=f"gemma3_270m tokenizer not found at {HF_MODEL_PATH}",
)


@pytest.fixture(scope="module")
def converted_path():
    from mammoth.hf_integration.from_hf.gemma3.tokenizer import prepare_text_only_tokenizer
    return prepare_text_only_tokenizer(HF_MODEL_PATH, VOCAB_SIZE)


@pytest.fixture(scope="module")
def hf_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(HF_MODEL_PATH, local_files_only=True)


def test_mammoth_bos_eos_are_gemma3_markers(converted_path, hf_tokenizer):
    from mammoth.constants import DefaultTokens
    from mammoth.inputters.vocab import HFTokenizerVocab

    vocab = HFTokenizerVocab(tokenizer_path=converted_path, tag="deu")
    assert vocab.specials[DefaultTokens.BOS] == hf_tokenizer.bos_token_id == 2
    assert vocab.specials[DefaultTokens.EOS] == hf_tokenizer.eos_token_id == 1
    assert vocab.specials[DefaultTokens.PAD] == hf_tokenizer.pad_token_id == 0


def test_names_are_swapped_not_removed(converted_path):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(converted_path)
    assert {name: tok.token_to_id(name) for name in ["<s>", "</s>", "<bos>", "<eos>"]} == {
        "<s>": 2, "</s>": 1, "<bos>": 203, "<eos>": 212,
    }
    # No holes: every id 0..VOCAB_SIZE-1 still has exactly one name.
    assert tok.get_vocab_size() == VOCAB_SIZE
    assert sorted(tok.get_vocab().values()) == list(range(VOCAB_SIZE))


def test_special_flags_stay_with_the_ids(converted_path):
    with open(converted_path, encoding="utf-8") as f:
        added = {t["id"]: t for t in json.load(f)["added_tokens"]}
    assert (added[2]["content"], added[2]["special"]) == ("<s>", True)
    assert (added[1]["content"], added[1]["special"]) == ("</s>", True)
    assert (added[203]["content"], added[203]["special"]) == ("<bos>", False)
    assert (added[212]["content"], added[212]["special"]) == ("<eos>", False)


@pytest.mark.parametrize("text", ["Das ist ein kurzer Satz Nummer 1.", "The quick brown fox.", "2 + 2 = 4"])
def test_text_encodes_to_the_same_ids(converted_path, hf_tokenizer, text):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(converted_path)
    # Including the start marker the tokenizer adds itself (post-processor, still id 2).
    assert tok.encode(text).ids == hf_tokenizer(text)["input_ids"]


def test_mammoth_numericalized_target_matches_gemma3(converted_path, hf_tokenizer):
    """What training feeds the decoder: tokens looked up by name, edges stripped, BOS/EOS added."""
    import torch

    from mammoth.constants import DefaultTokens
    from mammoth.inputters.vocab import HFTokenizerVocab

    vocab = HFTokenizerVocab(tokenizer_path=converted_path, tag="deu")
    text = "Das ist ein kurzer Satz Nummer 1."
    tokens = vocab.tokenize(text)
    ids = [vocab.tokenizer.token_to_id(t) for t in tokens]
    strip = {vocab.tokenizer.token_to_id(t) for t in ["<s>", "</s>", "<bos>", "<eos>"]}
    while ids and ids[0] in strip:
        ids = ids[1:]
    while ids and ids[-1] in strip:
        ids = ids[:-1]
    target = [vocab.specials[DefaultTokens.BOS], *ids, vocab.specials[DefaultTokens.EOS]]

    body = hf_tokenizer(text, add_special_tokens=False)["input_ids"]
    assert target == [hf_tokenizer.bos_token_id, *body, hf_tokenizer.eos_token_id]
    assert torch.tensor(target).max() < VOCAB_SIZE

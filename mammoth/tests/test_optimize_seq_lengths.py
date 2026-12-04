"""optimize_seq_lengths.py: batched tokenization gives the same lengths as encoding one line at a time.

Uses a tiny BPE tokenizer trained on synthetic text, so no real data or tokenizer files are needed.
"""
import gzip

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers, trainers

from mammoth.scripts.optimize_seq_lengths import profile_token_lengths

SRC_LINES = [
    "the cat sat on the mat",
    "",
    "  leading and trailing spaces  ",
    "a much longer sentence with many words to make the token count clearly larger than the others",
    "x",
    "unseenwordzzz qqq",
    "the mat",
    "on on on on on",
    "cat",
    "sat sat",
    "eleventh line",
]
TGT_LINES = [line[::-1] for line in SRC_LINES]


@pytest.fixture(scope="module")
def tokenizer_path(tmp_path_factory):
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    trainer = trainers.BpeTrainer(vocab_size=60, special_tokens=["<unk>"])
    tok.train_from_iterator(SRC_LINES + TGT_LINES, trainer=trainer)
    path = tmp_path_factory.mktemp("tok") / "tokenizer.json"
    tok.save(str(path))
    return str(path)


def _write(path, lines, gz=False):
    opener = gzip.open if gz else open
    with opener(path, "wt") as f:
        f.write("\n".join(lines) + "\n")
    return str(path)


def _reference(tok_path, lines):
    # The original behaviour: one encode() call per stripped line.
    tok = Tokenizer.from_file(tok_path)
    return [len(tok.encode(line.strip()).ids) for line in lines]


@pytest.mark.parametrize("batch_size", [1, 3, 4, 10_000])
def test_lengths_match_per_line_encode(tmp_path, tokenizer_path, batch_size):
    src = _write(tmp_path / "train.src", SRC_LINES)
    tgt = _write(tmp_path / "train.tgt", TGT_LINES)

    out = profile_token_lengths(src, tgt, tokenizer_path, batch_size=batch_size)

    assert out["src_lengths"] == _reference(tokenizer_path, SRC_LINES)
    assert out["tgt_lengths"] == _reference(tokenizer_path, TGT_LINES)


@pytest.mark.parametrize("max_samples", [1, 3, 4, 5, 100])
def test_max_samples_across_batches(tmp_path, tokenizer_path, max_samples):
    src = _write(tmp_path / "train.src", SRC_LINES)
    tgt = _write(tmp_path / "train.tgt", TGT_LINES)

    out = profile_token_lengths(src, tgt, tokenizer_path, max_samples=max_samples, batch_size=3)

    n = min(max_samples, len(SRC_LINES))
    assert out["src_lengths"] == _reference(tokenizer_path, SRC_LINES[:n])
    assert out["tgt_lengths"] == _reference(tokenizer_path, TGT_LINES[:n])


def test_gzip_and_tokenizer_cache(tmp_path, tokenizer_path):
    src = _write(tmp_path / "train.src.gz", SRC_LINES, gz=True)
    tgt = _write(tmp_path / "train.tgt.gz", TGT_LINES, gz=True)
    cache = {}

    out = profile_token_lengths(src, tgt, tokenizer_path, tokenizer_cache=cache, batch_size=4)

    assert out["src_lengths"] == _reference(tokenizer_path, SRC_LINES)
    assert out["tgt_lengths"] == _reference(tokenizer_path, TGT_LINES)
    assert list(cache) == [tokenizer_path]


def test_uneven_files_stop_at_shorter(tmp_path, tokenizer_path):
    src = _write(tmp_path / "train.src", SRC_LINES)
    tgt = _write(tmp_path / "train.tgt", TGT_LINES[:7])

    out = profile_token_lengths(src, tgt, tokenizer_path, batch_size=3)

    assert out["src_lengths"] == _reference(tokenizer_path, SRC_LINES[:7])
    assert out["tgt_lengths"] == _reference(tokenizer_path, TGT_LINES[:7])

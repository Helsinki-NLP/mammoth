"""
read_examples_from_files must not pass line endings to the tokenizer. Byte-level HF tokenizers
(Qwen3.5, Gemma3) turn "\n" into a real token, so every target became "<s> ... \n </s>": the model
learned to emit a newline before ending, and every loss/accuracy count had one extra token per line.
"""
import pytest

from mammoth.inputters.dataset import read_examples_from_files


def keep_string(string, side):
    return string


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_line_endings_are_not_tokenized(tmp_path, newline):
    src, tgt = tmp_path / "a.src", tmp_path / "a.tgt"
    src.write_bytes(f"Hello world.{newline}Last line without newline".encode())
    tgt.write_bytes(f" Hallo  Welt. {newline}Letzte Zeile".encode())
    examples = list(read_examples_from_files(str(src), str(tgt), tokenize_fn=keep_string))
    assert [ex["src"] for ex in examples] == ["Hello world.", "Last line without newline"]
    # Only the line ending goes; other whitespace is the data's own.
    assert [ex["tgt"] for ex in examples] == [" Hallo  Welt. ", "Letzte Zeile"]


def test_hf_tokenizer_gets_no_newline_token(tmp_path):
    from tokenizers import Tokenizer, models, pre_tokenizers

    from mammoth.inputters.vocab import HFTokenizerVocab

    tok = Tokenizer(models.BPE(vocab={c: i for i, c in enumerate("abĊĠ")}, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    path = tmp_path / "tokenizer.json"
    tok.save(str(path))
    vocab = HFTokenizerVocab(tokenizer_path=str(path))

    src = tmp_path / "a.src"
    src.write_text("ab ba\n")
    [example] = read_examples_from_files(str(src), None, tokenize_fn=lambda s, side: vocab.tokenize(s))
    assert example["src"] == ["a", "b", "Ġ", "b", "a"]

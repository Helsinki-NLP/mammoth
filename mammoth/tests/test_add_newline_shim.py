"""Tests for `tools/add_newline_shim.py` (issue #32, item 4).

Old tokenizers were trained on plain text where line breaks inside a document were
written as the two characters `\\n` (tabs as `\\t`). Mammoth now turns those escapes back
into real newlines before tokenizing, so an old tokenizer would see characters it was
never trained on. The shim adds a normalizer that writes real newlines/tabs back as
escapes, and a decoder step that turns the escapes into real newlines/tabs again.
Vocabulary, merges and token ids stay the same, so models trained with the old
tokenizer keep working.
"""

import importlib.util
import json
import os

import pytest

pytest.importorskip('tokenizers')

from tokenizers import Tokenizer, decoders, normalizers, pre_tokenizers  # noqa: E402
from tokenizers.models import BPE  # noqa: E402
from tokenizers.trainers import BpeTrainer  # noqa: E402

from mammoth.bin.build_vocab import train_tokenizer_from_texts  # noqa: E402
from mammoth.inputters.corpus_io import open_corpus_lines  # noqa: E402

TOOL_PATH = os.path.join(os.path.dirname(__file__), '..', '..', 'tools', 'add_newline_shim.py')


def _load_tool():
    spec = importlib.util.spec_from_file_location('add_newline_shim', TOOL_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tool = _load_tool()

# Training data as the old pipeline saw it: escapes are two literal characters.
ESCAPED_TEXTS = [
    'The lazy dog sleeps.\\nThe warm sun shines.',
    'First paragraph here.\\n\\nSecond paragraph here.',
    'Results:\\n- the quick fox\\n- the lazy dog',
    'Name\\tAge\\nAnna\\t31',
    'the quick brown fox jumps over the lazy dog',
]

# The same documents with real newlines and tabs, as Mammoth now gives them to the tokenizer.
REAL_TEXTS = [
    'The lazy dog sleeps.\nThe warm sun shines.',
    'First paragraph here.\n\nSecond paragraph here.',
    'Results:\n- the quick fox\n- the lazy dog',
    'Name\tAge\nAnna\t31',
    'the quick brown fox jumps over the lazy dog',
]


def _old_tokenizer(normalizer=None):
    """A tokenizer built like the old `mammoth_build_vocab` and Jörg's sent_doc tokenizers."""
    tokenizer = Tokenizer(BPE(unk_token='<unk>', byte_fallback=True))
    if normalizer is not None:
        tokenizer.normalizer = normalizer
    tokenizer.pre_tokenizer = pre_tokenizers.Metaspace(replacement='▁', prepend_scheme='always')
    tokenizer.decoder = decoders.Metaspace(replacement='▁', prepend_scheme='always')
    trainer = BpeTrainer(vocab_size=300, special_tokens=['</s>', '<pad>', '<s>', '<unk>'], show_progress=False)
    tokenizer.train_from_iterator(ESCAPED_TEXTS * 50, trainer)
    return tokenizer


@pytest.fixture(scope='module')
def old():
    return _old_tokenizer()


@pytest.fixture(scope='module')
def shimmed(old):
    return tool.add_newline_shim(Tokenizer.from_str(old.to_str()))


def _vocab_json(tokenizer):
    return json.loads(tokenizer.to_str())['model']


@pytest.mark.parametrize('escaped, real', list(zip(ESCAPED_TEXTS, REAL_TEXTS)))
def test_real_newlines_get_the_ids_the_old_tokenizer_gave_escapes(old, shimmed, escaped, real):
    assert shimmed.encode(real).ids == old.encode(escaped).ids


def test_vocab_and_merges_are_unchanged(old, shimmed):
    assert _vocab_json(shimmed) == _vocab_json(old)
    assert json.loads(shimmed.to_str())['added_tokens'] == json.loads(old.to_str())['added_tokens']


@pytest.mark.parametrize('real', REAL_TEXTS)
def test_decoding_gives_real_newlines_and_tabs(shimmed, real):
    assert shimmed.decode(shimmed.encode(real).ids) == real


def test_escape_split_over_two_tokens_still_decodes(shimmed):
    """A model may emit `\\` and `n` as separate tokens; that must still become a newline."""
    ids = [shimmed.token_to_id(t) for t in ['▁', 'a', '\\', 'n', 'b', '\\', 't', 'c']]
    assert None not in ids
    assert shimmed.decode(ids) == 'a\nb\tc'


def test_existing_normalizer_is_kept():
    old = _old_tokenizer(normalizer=normalizers.NFKC())
    shimmed = tool.add_newline_shim(Tokenizer.from_str(old.to_str()))
    # NFKC turns the ligature "ﬁ" into "fi"; that must still happen.
    assert shimmed.encode('ﬁne dog.\nThe sun').ids == old.encode('fine dog.\\nThe sun').ids


def test_save_and_reload_keeps_the_shim(shimmed, tmp_path):
    path = str(tmp_path / 'tokenizer.json')
    shimmed.save(path)
    reloaded = Tokenizer.from_file(path)
    assert reloaded.encode(REAL_TEXTS[1]).ids == shimmed.encode(REAL_TEXTS[1]).ids
    assert reloaded.decode(reloaded.encode(REAL_TEXTS[1]).ids) == REAL_TEXTS[1]


def test_has_newline_shim(old, shimmed):
    assert not tool.has_newline_shim(old)
    assert tool.has_newline_shim(shimmed)


def test_adding_the_shim_twice_changes_nothing(shimmed):
    twice = tool.add_newline_shim(Tokenizer.from_str(shimmed.to_str()))
    assert json.loads(twice.to_str()) == json.loads(shimmed.to_str())


def test_refuses_tokenizer_from_the_new_pipeline():
    """New tokenizers already learn real newlines; escaping them would break them."""
    new = train_tokenizer_from_texts(['a dog.\nThe sun.', 'the quick fox'] * 20, vocab_size=320)
    with pytest.raises(ValueError, match='real newlines'):
        tool.add_newline_shim(new)


def test_escaped_plain_text_read_by_mammoth_tokenizes_as_before(old, shimmed, tmp_path):
    """End to end: Mammoth unescapes the corpus line, the shim escapes it again for the old tokenizer."""
    path = tmp_path / 'train.txt'
    path.write_text(''.join(t + '\n' for t in ESCAPED_TEXTS), encoding='utf-8')
    examples = list(open_corpus_lines(str(path)))
    assert examples == REAL_TEXTS
    assert [shimmed.encode(e).ids for e in examples] == [old.encode(t).ids for t in ESCAPED_TEXTS]


def _write_tokenizer_dir(tokenizer, directory):
    os.makedirs(directory)
    tokenizer.save(os.path.join(directory, 'tokenizer.json'))
    with open(os.path.join(directory, 'tokenizer_config.json'), 'w') as f:
        json.dump({'tokenizer_class': 'PreTrainedTokenizerFast'}, f)


def test_cli_converts_a_tokenizer_directory(old, tmp_path):
    src, dst = str(tmp_path / 'old'), str(tmp_path / 'new')
    _write_tokenizer_dir(old, src)
    before = open(os.path.join(src, 'tokenizer.json')).read()

    tool.main(['--input', src, '--output', dst])

    converted = Tokenizer.from_file(os.path.join(dst, 'tokenizer.json'))
    assert tool.has_newline_shim(converted)
    assert converted.encode(REAL_TEXTS[0]).ids == old.encode(ESCAPED_TEXTS[0]).ids
    # The other files are copied; the input is left alone.
    assert json.load(open(os.path.join(dst, 'tokenizer_config.json'))) == {'tokenizer_class': 'PreTrainedTokenizerFast'}
    assert open(os.path.join(src, 'tokenizer.json')).read() == before


def test_cli_converts_a_tokenizer_file(old, tmp_path):
    src, dst = str(tmp_path / 'old.json'), str(tmp_path / 'out' / 'new.json')
    old.save(src)

    tool.main(['--input', src, '--output', dst])

    converted = Tokenizer.from_file(dst)
    assert tool.has_newline_shim(converted)
    assert converted.encode(REAL_TEXTS[3]).ids == old.encode(ESCAPED_TEXTS[3]).ids


def test_cli_refuses_to_overwrite_existing_output(old, tmp_path):
    src, dst = str(tmp_path / 'old.json'), str(tmp_path / 'new.json')
    old.save(src)
    old.save(dst)
    with pytest.raises(SystemExit):
        tool.main(['--input', src, '--output', dst])

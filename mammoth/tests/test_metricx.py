"""Tests for the MetricX scorer (mammoth/utils/metricx.py) and its trainer hook.

MetricX (https://github.com/google-research/metricx) is an mT5 model fine-tuned
to regress an MQM-style error score in [0, 25] (lower is better). The score is
the logit of one vocabulary entry (id 250089) at the first decoder step, with
decoder input id 0, clamped to [0, 25].

The unit tests use a tiny random MT5 model, so they run offline. The real-model
check is opt-in: MAMMOTH_TEST_METRICX=1 (downloads ~2.4 GB).
"""

import os
from types import SimpleNamespace

import pytest
import torch

from mammoth.utils import metricx
from mammoth.utils.metricx import MetricXScorer, make_input, metricx_version


# ---------------------------------------------------------------------------
# Input formatting (must match upstream predict.py exactly)
# ---------------------------------------------------------------------------

def test_make_input_v24_reference():
    assert make_input('S', 'H', 'R', version='24') == 'source: S candidate: H reference: R'


def test_make_input_v24_qe():
    assert make_input('S', 'H', None, version='24', qe=True) == 'source: S candidate: H'


def test_make_input_v23_reference():
    assert make_input('S', 'H', 'R', version='23') == 'candidate: H reference: R'


def test_make_input_v23_qe():
    assert make_input('S', 'H', None, version='23', qe=True) == 'candidate: H source: S'


def test_reference_required_unless_qe():
    with pytest.raises(ValueError):
        make_input('S', 'H', None, version='24')


@pytest.mark.parametrize('name,expected', [
    ('google/metricx-24-hybrid-large-v2p6-bfloat16', '24'),
    ('google/metricx-23-qe-xl-v2p0', '23'),
    ('/some/local/dir', '24'),
])
def test_metricx_version(name, expected):
    assert metricx_version(name) == expected


# ---------------------------------------------------------------------------
# Scoring with a tiny random MT5
# ---------------------------------------------------------------------------

class _FakeTokenizer:
    """Whitespace tokenizer: id = 2 + len(word); appends EOS=1; pad=0."""

    pad_token_id = 0
    eos_token_id = 1
    space_token_id = 99

    def convert_tokens_to_ids(self, token):
        assert token == metricx.SPACE_PIECE
        return self.space_token_id

    def __call__(self, text, max_length, truncation=True):
        ids = [2 + min(len(w), 50) for w in text.split()]
        if truncation:
            ids = ids[: max_length - 1]
        return {'input_ids': ids + [self.eos_token_id]}


@pytest.fixture(scope='module')
def tiny_model():
    from transformers import MT5Config, MT5ForConditionalGeneration

    torch.manual_seed(0)
    config = MT5Config(
        vocab_size=metricx.SCORE_TOKEN_ID + 1,
        d_model=8, d_kv=4, d_ff=16, num_layers=1, num_decoder_layers=1, num_heads=2,
        tie_word_embeddings=False, decoder_start_token_id=0, pad_token_id=0, eos_token_id=1,
    )
    model = MT5ForConditionalGeneration(config).eval()
    # Spread the score-token logit so some predictions fall inside (0, 25).
    with torch.no_grad():
        model.lm_head.weight[metricx.SCORE_TOKEN_ID].mul_(200.0)
    return model


def _reference_scores(model, tokenizer, inputs, max_len):
    """Score one example at a time, as upstream MT5ForRegression does."""
    out = []
    for text in inputs:
        ids = tokenizer(text, max_length=max_len)['input_ids'][:-1]  # upstream drops EOS
        with torch.no_grad():
            logits = model(
                input_ids=torch.tensor([ids]),
                attention_mask=torch.ones(1, len(ids), dtype=torch.long),
                decoder_input_ids=torch.zeros(1, 1, dtype=torch.long),
            ).logits
        out.append(float(logits[0, 0, metricx.SCORE_TOKEN_ID].clamp(0, 25)))
    return out


def _scorer(model, **kw):
    return MetricXScorer(model=model, tokenizer=_FakeTokenizer(), version='24', **kw)


def test_scores_match_unbatched_reference(tiny_model):
    srcs = ['a b', 'one two three four five', 'x']
    hyps = ['hello', 'a much longer candidate sentence here', 'yy zz']
    refs = ['hello there', 'ref', 'another reference text']
    scorer = _scorer(tiny_model, batch_size=2)

    got = scorer.score(hyps, references=refs, sources=srcs)
    inputs = [make_input(s, h, r, version='24') for s, h, r in zip(srcs, hyps, refs)]
    want = _reference_scores(tiny_model, _FakeTokenizer(), inputs, scorer.max_input_length)

    assert got == pytest.approx(want, abs=1e-4)
    assert all(0.0 <= v <= 25.0 for v in got)


def test_qe_mode_ignores_references(tiny_model):
    scorer = _scorer(tiny_model, qe=True)
    a = scorer.score(['h one', 'h two'], references=None, sources=['s1', 's2 s2'])
    inputs = [make_input(s, h, None, version='24', qe=True) for s, h in [('s1', 'h one'), ('s2 s2', 'h two')]]
    assert a == pytest.approx(_reference_scores(tiny_model, _FakeTokenizer(), inputs, scorer.max_input_length), abs=1e-4)


def test_length_mismatch_rejected(tiny_model):
    with pytest.raises(ValueError):
        _scorer(tiny_model).score(['a', 'b'], references=['a'], sources=['a', 'b'])


def test_empty_input_returns_empty(tiny_model):
    assert _scorer(tiny_model).score([], references=[], sources=[]) == []


def test_offload_returns_model_to_cpu(tiny_model):
    scorer = _scorer(tiny_model, device='cpu', offload_to_cpu=True)
    scorer.score(['a'], references=['a'], sources=['a'])
    assert next(tiny_model.parameters()).device.type == 'cpu'


# ---------------------------------------------------------------------------
# Trailing whitespace: upstream's tokenizer (transformers 4.30) keeps a final
# '▁' piece that newer tokenizers drop. Without it, an empty QE hypothesis
# scored 2.97 instead of upstream's 5.78.
# ---------------------------------------------------------------------------

def test_trailing_whitespace_keeps_space_piece(tiny_model):
    scorer = _scorer(tiny_model)
    tok = _FakeTokenizer()
    assert scorer._encode(['a b ']) == [[3, 3, tok.space_token_id]]
    assert scorer._encode(['a b\n']) == [[3, 3, tok.space_token_id]]
    assert scorer._encode(['a b']) == [[3, 3]]


def test_trailing_space_piece_respects_max_length(tiny_model):
    scorer = _scorer(tiny_model, max_input_length=3)
    # Truncated to max_length - 1 pieces + EOS, EOS dropped: no room for '▁'.
    assert scorer._encode(['a b c d ']) == [[3, 3]]


# Token ids produced by upstream's tokenizer (google/mt5-xl, transformers 4.30.2),
# final EOS removed as upstream predict.py does.
_UPSTREAM_IDS = {
    'source: a candidate: ': [10219, 267, 259, 262, 259, 53939, 267, 259],
    'source: a candidate:  ': [10219, 267, 259, 262, 259, 53939, 267, 259],
    'source: a candidate: b ': [10219, 267, 259, 262, 259, 53939, 267, 330, 259],
    'source: a candidate:  b': [10219, 267, 259, 262, 259, 53939, 267, 330],
    'source: a  candidate: b': [10219, 267, 259, 262, 259, 53939, 267, 330],
    'source: a candidate: b\n': [10219, 267, 259, 262, 259, 53939, 267, 330, 259],
    'source: a candidate: b\t': [10219, 267, 259, 262, 259, 53939, 267, 330, 259],
    ' source: a candidate: b': [10219, 267, 259, 262, 259, 53939, 267, 330],
    'source: a candidate: b reference: c ': [10219, 267, 259, 262, 259, 53939, 267, 330, 33749, 267, 317, 259],
    'source: a candidate: b reference: ': [10219, 267, 259, 262, 259, 53939, 267, 330, 33749, 267, 259],
}


@pytest.fixture(scope='module')
def mt5_tokenizer():
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(metricx.DEFAULT_TOKENIZER, local_files_only=True)
    except Exception:
        pytest.skip('google/mt5-xl tokenizer not in the local HF cache')


@pytest.mark.parametrize('text', list(_UPSTREAM_IDS))
def test_encode_matches_upstream_token_ids(tiny_model, mt5_tokenizer, text):
    scorer = MetricXScorer(model=tiny_model, tokenizer=mt5_tokenizer, version='24')
    assert scorer._encode([text]) == [_UPSTREAM_IDS[text]]


# ---------------------------------------------------------------------------
# Trainer hook
# ---------------------------------------------------------------------------

class _ConstScorer:
    def __init__(self):
        self.calls = []

    def score(self, hypotheses, references=None, sources=None):
        self.calls.append((list(hypotheses), list(references), list(sources)))
        return [float(len(h)) for h in hypotheses]


def test_trainer_metricx_per_task_and_mean():
    from mammoth.trainer import Trainer

    fake = _ConstScorer()
    fake_self = SimpleNamespace(_get_metricx_scorer=lambda: fake)
    preds = {'t1': ['aa', 'aaaa'], 't2': ['a']}
    refs = {'t1': ['r', 'r'], 't2': ['r']}
    srcs = {'t1': ['s', 's'], 't2': ['s']}

    metrics = Trainer._compute_validation_metrics(fake_self, preds, refs, ['metricx'], sources_by_direction=srcs)

    assert metrics['metricx/t1'] == pytest.approx(3.0)  # segment mean
    assert metrics['metricx/t2'] == pytest.approx(1.0)
    assert metrics['metricx'] == pytest.approx(2.0)  # mean over tasks
    assert fake.calls[0] == (['aa', 'aaaa'], ['r', 'r'], ['s', 's'])


def test_trainer_without_metricx_never_builds_scorer():
    from mammoth.trainer import Trainer

    def boom():
        raise AssertionError('scorer should not be built')

    fake_self = SimpleNamespace(_get_metricx_scorer=boom)
    metrics = Trainer._compute_validation_metrics(fake_self, {'t': ['a b']}, {'t': ['a b']}, ['chrf'])
    assert 'chrf/t' in metrics


def test_mean_metricx_is_lower_is_better():
    from mammoth.utils.model_saver import BEST_MODEL_METRICS

    assert BEST_MODEL_METRICS['mean_metricx'] == ('metricx', False)


# ---------------------------------------------------------------------------
# Real checkpoint (opt-in)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not os.environ.get('MAMMOTH_TEST_METRICX'), reason='set MAMMOTH_TEST_METRICX=1 to download MetricX')
def test_real_metricx24_ranks_good_above_bad():
    scorer = MetricXScorer(batch_size=2)
    src = ['Der Hund schläft auf dem Sofa.'] * 2
    ref = ['The dog is sleeping on the sofa.'] * 2
    good, bad = scorer.score(
        ['The dog is sleeping on the sofa.', 'Banana telephone purple yesterday.'],
        references=ref,
        sources=src,
    )
    assert good < bad
    assert good < 3.0

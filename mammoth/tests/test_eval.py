"""Tests for the shared scoring API (mammoth/eval) used by validation and mammoth_eval."""

import pytest
import sacrebleu

from mammoth.eval import METRICS, Evaluator, Metric, evaluate

HYPS = ['the cat sat on the mat', 'hello world', 'a dog barks']
REFS = ['the cat sat on the mat', 'hello there world', 'the dog is barking']
SRCS = ['s1', 's2', 's3']


# ---------------------------------------------------------------------------
# BLEU / chrF
# ---------------------------------------------------------------------------

def test_bleu_chrf_match_sacrebleu():
    result = evaluate(HYPS, REFS)
    assert result['scores']['bleu'] == pytest.approx(sacrebleu.corpus_bleu(HYPS, [REFS]).score)
    assert result['scores']['chrf'] == pytest.approx(sacrebleu.corpus_chrf(HYPS, [REFS]).score)


def test_signatures_reported():
    result = evaluate(HYPS, REFS, metrics=['bleu', 'chrf'])
    assert result['signatures']['bleu'].startswith('nrefs:1|')
    assert 'tok:13a' in result['signatures']['bleu']
    assert result['signatures']['chrf'].startswith('nrefs:1|')


def test_bleu_tokenize_passed_through():
    hyps, refs = ['我喜欢猫'], ['我喜欢狗']
    result = evaluate(hyps, refs, metrics=['bleu'], bleu_tokenize='zh')
    assert 'tok:zh' in result['signatures']['bleu']
    assert result['scores']['bleu'] == pytest.approx(
        sacrebleu.corpus_bleu(hyps, [refs], tokenize='zh').score)


def test_only_requested_metrics():
    result = evaluate(HYPS, REFS, metrics=['chrf'])
    assert set(result['scores']) == {'chrf'}


def test_sources_accepted():
    assert evaluate(HYPS, REFS, SRCS)['scores'] == evaluate(HYPS, REFS)['scores']


# ---------------------------------------------------------------------------
# Registry: a new metric is one entry
# ---------------------------------------------------------------------------

def test_registry_has_direction():
    assert METRICS['bleu'].higher_is_better
    assert METRICS['chrf'].higher_is_better


def test_new_metric_is_one_registry_entry(monkeypatch):
    calls = []

    def length_ratio(ev, hyps, refs, srcs):
        calls.append((hyps, refs, srcs))
        return 1.5, 'length:v1', [0.5] * len(hyps)

    monkeypatch.setitem(METRICS, 'len', Metric(length_ratio, higher_is_better=False,
                                               needs_references=lambda ev: False))
    result = evaluate(HYPS, sources=SRCS, metrics=['len'])
    assert result == {'scores': {'len': 1.5}, 'signatures': {'len': 'length:v1'},
                      'segment_scores': {'len': [0.5] * 3}}
    assert calls == [(HYPS, None, SRCS)]


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------

def test_unknown_metric_rejected():
    with pytest.raises(ValueError, match='unknown metric'):
        Evaluator(metrics=['bleu', 'comet'])


@pytest.mark.parametrize('metric', ['bleu', 'chrf'])
def test_references_required(metric):
    with pytest.raises(ValueError, match='needs references'):
        evaluate(HYPS, metrics=[metric])


def test_reference_length_mismatch():
    with pytest.raises(ValueError, match='3 hypotheses but 2 references'):
        evaluate(HYPS, REFS[:2])


def test_source_length_mismatch():
    with pytest.raises(ValueError, match='3 hypotheses but 1 sources'):
        evaluate(HYPS, REFS, SRCS[:1])


def test_empty_input_rejected():
    with pytest.raises(ValueError, match='no hypotheses'):
        evaluate([], [])


# ---------------------------------------------------------------------------
# Several corpora (language pairs)
# ---------------------------------------------------------------------------

PREDS = {'en-fi': ['the cat sat on the mat', 'hello world'], 'en-de': ['completely wrong output']}
GOLD = {'en-fi': ['the cat sat on the mat', 'hello world'], 'en-de': ['a different reference']}


def test_score_many_rows_and_mean():
    result = Evaluator(metrics=['bleu', 'chrf']).score_many(PREDS, GOLD)
    assert list(result['scores']) == ['en-fi', 'en-de']
    for metric in ('bleu', 'chrf'):
        rows = [result['scores'][name][metric] for name in PREDS]
        assert result['mean'][metric] == pytest.approx(sum(rows) / len(rows))
        assert result['signatures'][metric].startswith('nrefs:1|')


def test_score_many_lenient_skips_empty_and_isolates_errors(monkeypatch):
    def flaky(ev, hyps, refs, srcs):
        if hyps == PREDS['en-de']:
            raise RuntimeError('boom')
        return 1.0, 'flaky', None

    monkeypatch.setitem(METRICS, 'flaky', Metric(flaky))
    preds = {**PREDS, 'empty': []}
    gold = {**GOLD, 'empty': ['x']}
    result = Evaluator(metrics=['chrf', 'flaky']).score_many(preds, gold, strict=False)
    assert 'empty' not in result['scores']
    assert set(result['scores']['en-de']) == {'chrf'}  # flaky failed, chrf kept
    assert result['mean']['flaky'] == 1.0


def test_score_many_strict_raises():
    with pytest.raises(ValueError, match='a: 2 hypotheses but 1 references'):
        Evaluator(metrics=['bleu']).score_many({'a': ['x', 'y']}, {'a': ['x']})


# ---------------------------------------------------------------------------
# Trainer validation and the eval API agree
# ---------------------------------------------------------------------------

def test_trainer_matches_eval_api():
    from mammoth.trainer import Trainer

    metrics = Trainer._compute_validation_metrics(None, PREDS, GOLD, ['bleu', 'chrf'])

    result = Evaluator(metrics=['bleu', 'chrf']).score_many(PREDS, GOLD)
    expected = {f'{m}/{name}': v for name, row in result['scores'].items() for m, v in row.items()}
    expected.update(result['mean'])
    assert metrics == expected
    for name in PREDS:
        single = evaluate(PREDS[name], GOLD[name])
        assert metrics[f'bleu/{name}'] == single['scores']['bleu']
        assert metrics[f'chrf/{name}'] == single['scores']['chrf']
        assert single['scores']['bleu'] == sacrebleu.corpus_bleu(PREDS[name], [GOLD[name]]).score

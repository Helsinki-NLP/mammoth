"""Corpus-level translation scores: BLEU and chrF (sacrebleu).

One implementation shared by training validation (``Trainer._compute_validation_metrics``) and
the ``mammoth_eval`` command. To add a metric, write a function with the signature of
``_bleu`` below and add one entry to ``METRICS`` (plus any options it needs on ``Evaluator``).
"""

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Sequence

from mammoth.utils.logging import logger


@dataclass(frozen=True)
class Metric:
    """A metric in the registry.

    ``fn(evaluator, hypotheses, references, sources)`` returns ``(score, signature, segment
    scores or None)``. ``needs_references(evaluator)`` says whether references are required.
    """

    fn: Callable
    higher_is_better: bool = True
    needs_references: Callable = lambda evaluator: True


def _bleu(ev, hyps, refs, srcs):
    from sacrebleu.metrics import BLEU

    metric = BLEU() if ev.bleu_tokenize is None else BLEU(tokenize=ev.bleu_tokenize)
    score = metric.corpus_score(list(hyps), [list(refs)])
    return score.score, str(metric.get_signature()), None


def _chrf(ev, hyps, refs, srcs):
    from sacrebleu.metrics import CHRF

    metric = CHRF()
    score = metric.corpus_score(list(hyps), [list(refs)])
    return score.score, str(metric.get_signature()), None


METRICS: Dict[str, Metric] = {
    'bleu': Metric(_bleu),
    'chrf': Metric(_chrf),
}


def _check_metrics(metrics):
    unknown = [m for m in metrics if m not in METRICS]
    if unknown:
        raise ValueError(f'unknown metric(s) {unknown}; choose from {sorted(METRICS)}')
    return list(metrics)


class Evaluator:
    """Scores translations with a fixed set of metrics.

    Args:
        metrics: names from ``METRICS``.
        bleu_tokenize: sacrebleu BLEU tokenizer ('13a' by default; e.g. 'zh', 'ja-mecab', 'flores200').
    """

    def __init__(self, metrics: Sequence[str] = ('bleu', 'chrf'), bleu_tokenize: Optional[str] = None):
        self.metrics = _check_metrics(metrics)
        self.bleu_tokenize = bleu_tokenize

    def _score_one(self, name, hyps, refs, srcs):
        if not hyps:
            raise ValueError('no hypotheses to score')
        if refs is None and METRICS[name].needs_references(self):
            raise ValueError(f'{name} needs references')
        if refs is not None and len(refs) != len(hyps):
            raise ValueError(f'{len(hyps)} hypotheses but {len(refs)} references')
        if srcs is not None and len(srcs) != len(hyps):
            raise ValueError(f'{len(hyps)} hypotheses but {len(srcs)} sources')
        return METRICS[name].fn(self, hyps, refs, srcs)

    def score(self, hypotheses, references=None, sources=None) -> dict:
        """Score one corpus. ``sources`` are passed to metrics that read them.

        Returns ``{'scores': {metric: value}, 'signatures': {metric: str},
        'segment_scores': {metric: [per-segment values]}}`` (segment scores only for metrics
        that produce them).
        """
        result = {'scores': {}, 'signatures': {}, 'segment_scores': {}}
        for name in self.metrics:
            value, signature, segments = self._score_one(name, hypotheses, references, sources)
            result['scores'][name] = value
            result['signatures'][name] = signature
            if segments is not None:
                result['segment_scores'][name] = segments
        return result

    def score_many(self, hypotheses, references=None, sources=None, strict=True) -> dict:
        """Score several corpora (e.g. language pairs), each given as ``{name: [segments]}``.

        Returns ``{'scores': {name: {metric: value}}, 'mean': {metric: mean over names},
        'signatures': {metric: str}, 'segment_scores': {name: {metric: [...]}}}``.

        ``strict=False`` (training validation) skips empty corpora and logs a warning for a
        metric that fails on one corpus instead of raising; the mean covers what was scored.
        """
        references = references or {}
        sources = sources or {}
        result = {'scores': {}, 'mean': {}, 'signatures': {}, 'segment_scores': {}}
        for name, hyps in hypotheses.items():
            refs, srcs = references.get(name), sources.get(name)
            if not strict and (not hyps or (refs is not None and not refs)):
                logger.warning(f'Skipping {name}: empty predictions or references')
                continue
            for metric in self.metrics:
                try:
                    value, signature, segments = self._score_one(metric, hyps, refs, srcs)
                except Exception as e:
                    if strict:
                        raise ValueError(f'{name}: {e}') from e
                    logger.warning(f'Error computing {metric} for {name}: {e}')
                    continue
                result['scores'].setdefault(name, {})[metric] = value
                result['signatures'][metric] = signature
                if segments is not None:
                    result['segment_scores'].setdefault(name, {})[metric] = segments
        for metric in self.metrics:
            values = [row[metric] for row in result['scores'].values() if metric in row]
            if values:
                result['mean'][metric] = sum(values) / len(values)
        return result


def evaluate(hypotheses, references=None, sources=None, metrics=('bleu', 'chrf'), **kwargs) -> dict:
    """Score one corpus; see ``Evaluator`` for the options and ``Evaluator.score`` for the result."""
    return Evaluator(metrics=metrics, **kwargs).score(hypotheses, references, sources)

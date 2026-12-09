"""MetricX translation-quality scorer (https://github.com/google-research/metricx).

MetricX is an mT5 model fine-tuned to predict an MQM-style error score in
[0, 25]: **lower is better**. Upstream wraps it in a custom ``MT5ForRegression``
class that depends on a transformers 4.30 private name. The weights have the
same layout as ``MT5ForConditionalGeneration``, so this module loads them with
that class and reproduces the regression head:

    run one decoder step with decoder input id 0,
    take the logit of vocabulary id 250089 (``<extra_id_10>``),
    clamp it to [0, 25].

Input strings and the dropped trailing EOS follow upstream ``predict.py``.
Upstream's tokenizer (transformers 4.30) also keeps a final ``▁`` piece when
the text ends in whitespace (e.g. an empty QE hypothesis); newer tokenizers
drop it, so it is added back here. Without it the scores differ by up to ~3.
"""

from typing import List, Optional, Sequence

import torch

SCORE_TOKEN_ID = 250089
SPACE_PIECE = '▁'
MIN_SCORE, MAX_SCORE = 0.0, 25.0
DEFAULT_MODEL = 'google/metricx-24-hybrid-large-v2p6-bfloat16'
DEFAULT_TOKENIZER = 'google/mt5-xl'
# Lengths the models were trained with; upstream warns against going higher.
MAX_INPUT_LENGTH = {'23': 1024, '24': 1536}


def metricx_version(model_name: str) -> str:
    """'23' for MetricX-23 checkpoints, else '24'."""
    return '23' if 'metricx-23' in model_name.lower() else '24'


def make_input(source: Optional[str], hypothesis: str, reference: Optional[str], version: str = '24', qe: bool = False):
    """Build the model input string exactly as upstream ``predict.py`` does."""
    if not qe and reference is None:
        raise ValueError('MetricX needs a reference unless qe=True')
    if version == '23':
        if qe:
            return f'candidate: {hypothesis} source: {source}'
        return f'candidate: {hypothesis} reference: {reference}'
    text = f'source: {source} candidate: {hypothesis}'
    return text if qe else f'{text} reference: {reference}'


class MetricXScorer:
    """Segment-level MetricX scores for lists of translations.

    Args:
        model_name: HF hub id or local dir of a MetricX checkpoint.
        tokenizer_name: tokenizer (upstream uses ``google/mt5-xl`` for every size).
        device: where to run the model.
        batch_size: segments per forward pass.
        qe: quality estimation (no reference). MetricX-24 hybrid models do
            both; MetricX-23 has separate ``-qe-`` checkpoints, detected by name.
        offload_to_cpu: keep the model on CPU between ``score`` calls (frees
            GPU memory for training when used as a validation metric).
        model / tokenizer / version: inject preloaded objects (tests).
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        tokenizer_name: str = DEFAULT_TOKENIZER,
        device='cpu',
        batch_size: int = 8,
        qe: bool = False,
        offload_to_cpu: bool = False,
        max_input_length: Optional[int] = None,
        model=None,
        tokenizer=None,
        version: Optional[str] = None,
    ):
        self.version = version or metricx_version(model_name)
        self.qe = qe or (self.version == '23' and '-qe-' in model_name.lower())
        self.max_input_length = max_input_length or MAX_INPUT_LENGTH[self.version]
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.offload_to_cpu = offload_to_cpu
        if tokenizer is None:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        if model is None:
            from transformers import MT5ForConditionalGeneration

            model = MT5ForConditionalGeneration.from_pretrained(model_name, torch_dtype='auto')
        self.tokenizer = tokenizer
        self.model = model.eval()
        self.model.to('cpu' if offload_to_cpu else self.device)

    def _encode(self, texts: Sequence[str]) -> List[List[int]]:
        # Upstream: truncate to max length, then drop the final (EOS) token.
        space_id = self.tokenizer.convert_tokens_to_ids(SPACE_PIECE)
        encoded = []
        for t in texts:
            ids = list(self.tokenizer(t, max_length=self.max_input_length, truncation=True)['input_ids'][:-1])
            # Match upstream's tokenizer: a trailing whitespace keeps a final '▁'
            # piece (unless truncation already filled the input).
            if t[-1:].isspace() and len(ids) < self.max_input_length - 1:
                ids.append(space_id)
            encoded.append(ids)
        return encoded

    @torch.no_grad()
    def _score_batch(self, batch_ids: List[List[int]]) -> List[float]:
        pad = self.tokenizer.pad_token_id
        width = max(len(ids) for ids in batch_ids)
        input_ids = torch.full((len(batch_ids), width), pad, dtype=torch.long)
        mask = torch.zeros_like(input_ids)
        for i, ids in enumerate(batch_ids):
            input_ids[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            mask[i, : len(ids)] = 1
        logits = self.model(
            input_ids=input_ids.to(self.device),
            attention_mask=mask.to(self.device),
            decoder_input_ids=torch.zeros(len(batch_ids), 1, dtype=torch.long, device=self.device),
        ).logits
        return logits[:, 0, SCORE_TOKEN_ID].float().clamp(MIN_SCORE, MAX_SCORE).tolist()

    def score(
        self,
        hypotheses: Sequence[str],
        references: Optional[Sequence[str]] = None,
        sources: Optional[Sequence[str]] = None,
    ) -> List[float]:
        """One score per hypothesis, in input order (lower is better)."""
        n = len(hypotheses)
        if not self.qe and (references is None or len(references) != n):
            raise ValueError('references must be given, one per hypothesis')
        if (self.qe or self.version == '24') and (sources is None or len(sources) != n):
            raise ValueError('sources must be given, one per hypothesis')
        if n == 0:
            return []

        texts = [
            make_input(
                sources[i] if sources is not None else None,
                hypotheses[i],
                None if self.qe else references[i],
                version=self.version,
                qe=self.qe,
            )
            for i in range(n)
        ]
        encoded = self._encode(texts)
        # Sort by length so batches carry little padding; restore order at the end.
        order = sorted(range(n), key=lambda i: len(encoded[i]))
        scores = [0.0] * n
        if self.offload_to_cpu:
            self.model.to(self.device)
        try:
            for start in range(0, n, self.batch_size):
                idx = order[start : start + self.batch_size]
                for i, s in zip(idx, self._score_batch([encoded[i] for i in idx])):
                    scores[i] = s
        finally:
            if self.offload_to_cpu:
                self.model.to('cpu')
                if self.device.type == 'cuda':
                    torch.cuda.empty_cache()
        return scores

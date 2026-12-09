# Evaluating Translations

`mammoth_eval` scores translation files with BLEU and chrF ([sacrebleu](https://github.com/mjpost/sacrebleu)). It uses the same code as the `valid_metrics` scores computed during training, so a number from `mammoth_eval` and a validation number for the same translations are identical.

## Command line

Files are plain text with one segment per line. The translation and its reference must have the same number of lines.

```bash
mammoth_eval --hyp out.fi --ref ref.fi
```

```text
            bleu      chrf
out.fi     47.62     87.64

bleu: nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0
chrf: nrefs:1|case:mixed|eff:yes|nc:6|nw:0|space:no|version:2.6.0
```

The last lines are the sacrebleu signatures. Report them with your scores, so others know exactly how the scores were computed.

Several language pairs are scored in one call: give one `--ref` file per `--hyp` file, in the same order. `--names` sets the row names (the default is the file names). A `mean` row follows, the mean over pairs, as in training validation.

```bash
mammoth_eval --hyp out.fi out.de --ref ref.fi ref.de --names en-fi en-de --json scores.json
```

```text
           bleu      chrf
en-fi     47.62     87.64
en-de     42.10     67.11
mean      44.86     77.37
```

| Option | Meaning |
|---|---|
| `--metrics bleu chrf` | Metrics to compute (default: both). |
| `--bleu-tokenize zh` | sacrebleu BLEU tokenizer, for example `zh`, `ja-mecab`, `ko-mecab` or `flores200` (default `13a`). Use `zh` for Chinese and `ja-mecab` for Japanese targets. |
| `--json PATH` | Also write all scores, means and signatures as JSON. |

## Python API

```python
from mammoth.eval import Evaluator, evaluate

result = evaluate(hypotheses, references, metrics=['bleu', 'chrf'])
result['scores']        # {'bleu': 47.62, 'chrf': 87.64}
result['signatures']    # {'bleu': 'nrefs:1|case:mixed|...', 'chrf': ...}

evaluator = Evaluator(metrics=['bleu'], bleu_tokenize='zh')
result = evaluator.score_many(
    {'en-zh': hyps_zh, 'en-ja': hyps_ja},       # {name: [segments]}
    {'en-zh': refs_zh, 'en-ja': refs_ja},
)
result['scores']        # {'en-zh': {'bleu': ...}, 'en-ja': {'bleu': ...}}
result['mean']          # {'bleu': ...}
```

`evaluate()` scores one corpus. An `Evaluator` keeps its settings and can be reused for many systems and language pairs; `score_many()` gives one row per pair and the mean. Both raise `ValueError` for an unknown metric name, missing references, or lists of different lengths.

Metrics live in the registry `mammoth.eval.METRICS`: adding a metric means adding one function and one entry there.

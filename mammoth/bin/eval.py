"""mammoth_eval: score translation files with BLEU and chrF.

    mammoth_eval --hyp out.fi --ref ref.fi
    mammoth_eval --hyp a.fi b.de --ref ra.fi rb.de --names en-fi en-de --json scores.json
    mammoth_eval --hyp out.zh --ref ref.zh --metrics bleu --bleu-tokenize zh

Files are plain text, one segment per line. Give one --ref file per --hyp file, in the same
order. With several pairs, a mean row follows (as in training validation).
"""

import argparse
import json
import os

from sacrebleu.metrics import BLEU

from mammoth.eval import METRICS, Evaluator


def get_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog='mammoth_eval', description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--hyp', nargs='+', required=True, help='Translation file(s) to score.')
    p.add_argument('--ref', nargs='+', help='Reference file(s), one per --hyp file.')
    p.add_argument('--names', nargs='+', help='Row names, one per --hyp file (default: file names).')
    p.add_argument('--metrics', nargs='+', default=['bleu', 'chrf'], choices=sorted(METRICS),
                   help='Metrics to compute (default: bleu chrf).')
    p.add_argument('--bleu-tokenize', choices=list(BLEU.TOKENIZERS), metavar='TOKENIZER',
                   help="sacrebleu BLEU tokenizer: %(choices)s (default: sacrebleu's 13a).")
    p.add_argument('--json', metavar='PATH', help='Write all scores and signatures as JSON.')
    return p


def _read_lines(path):
    with open(path, encoding='utf-8') as f:
        return [line.rstrip('\r\n') for line in f]


def _default_names(paths):
    names = [os.path.basename(p) for p in paths]
    return names if len(set(names)) == len(names) else list(paths)


def _format_table(result, metrics):
    rows = list(result['scores'].items())
    if len(rows) > 1:
        rows.append(('mean', result['mean']))
    width = max(len(name) for name, _ in rows)
    lines = [f"{'':<{width}}" + ''.join(f'{m:>10}' for m in metrics)]
    for name, row in rows:
        lines.append(f'{name:<{width}}' + ''.join(f'{row[m]:>10.2f}' if m in row else f"{'-':>10}" for m in metrics))
    lines.append('')
    for metric in metrics:
        if metric in result['signatures']:
            note = ' (lower is better)' if not METRICS[metric].higher_is_better else ''
            lines.append(f"{metric}{note}: {result['signatures'][metric]}")
    return '\n'.join(lines)


def main(argv=None):
    parser = get_parser()
    args = parser.parse_args(argv)

    n = len(args.hyp)
    for flag in ('ref', 'names'):
        given = getattr(args, flag)
        if given is not None and len(given) != n:
            parser.error(f'--{flag} needs one value per --hyp file ({n}), got {len(given)}')
    names = args.names or _default_names(args.hyp)
    if len(set(names)) != n:
        parser.error('--names must be unique')

    hyps, refs = {}, {}
    for i, name in enumerate(names):
        hyps[name] = _read_lines(args.hyp[i])
        if args.ref is not None:
            refs[name] = _read_lines(args.ref[i])
            if len(refs[name]) != len(hyps[name]):
                parser.error(f'{name}: {args.hyp[i]} has {len(hyps[name])} lines but '
                             f'{args.ref[i]} has {len(refs[name])} lines')

    try:
        evaluator = Evaluator(metrics=args.metrics, bleu_tokenize=args.bleu_tokenize)
        result = evaluator.score_many(hyps, refs or None)
    except ValueError as e:
        parser.error(str(e))

    print(_format_table(result, args.metrics))
    if args.json:
        with open(args.json, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)


if __name__ == '__main__':
    main()

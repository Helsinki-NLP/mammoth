"""Group line-based parallel corpora into paragraph-level JSONL mock data.

Each input file has one example per line (plain or .gz): a sentence, or a
document whose newlines and tabs are escaped as \\n and \\t (and backslashes as
\\\\), as in MultiSynth. Escapes become real characters in the JSONL. Every N consecutive
lines are joined into one {"text": ...} record. Several input files (e.g. src
and tgt) are read in lockstep, so record i of every output covers the same
line numbers and the files stay aligned.

    python tools/lines_to_jsonl.py \
        --inputs train.eng.gz train.spa.gz \
        --outputs train.eng.jsonl.gz train.spa.jsonl.gz \
        --group-size 4

With --min-group/--max-group each record gets a random size in that range
(the same size for all files), which gives mixed-length mock data.

Lines are joined with a separator picked at random from --sep (default: "\n"
or "\n\n", i.e. line break or paragraph break). Each join point gets its own
pick, and all files use the same picks, so src and tgt have the same layout.
"""

import argparse
import gzip
import json
import random

from mammoth.inputters.corpus_io import unescape_text


def _open(path, mode):
    if str(path).endswith('.gz'):
        return gzip.open(path, mode + 't', encoding='utf-8')
    return open(path, mode, encoding='utf-8')


def _join(lines, seps):
    text = lines[0]
    for sep, line in zip(seps, lines[1:]):
        text += sep + line
    return text


def convert(args):
    readers = [_open(p, 'r') for p in args.inputs]
    writers = [_open(p, 'w') for p in args.outputs]
    n_records = 0
    n_lines = 0
    try:
        rng = random.Random(args.seed)
        done = False
        while not done and (args.max_records is None or n_records < args.max_records):
            if args.min_group is not None:
                size = rng.randint(args.min_group, args.max_group)
            else:
                size = args.group_size
            groups = [[] for _ in readers]
            for _ in range(size):
                lines = [r.readline() for r in readers]
                ended = [line == '' for line in lines]
                if any(ended):
                    if not all(ended):
                        raise ValueError(f'input files have different line counts (mismatch after line {n_lines})')
                    done = True
                    break
                n_lines += 1
                for group, line in zip(groups, lines):
                    group.append(unescape_text(line.rstrip('\r\n')))
            if not groups[0]:
                break
            seps = [rng.choice(args.sep) for _ in range(len(groups[0]) - 1)]
            for writer, group in zip(writers, groups):
                writer.write(json.dumps({'text': _join(group, seps)}, ensure_ascii=False) + '\n')
            n_records += 1
    finally:
        for f in readers + writers:
            f.close()
    print(f'{n_lines} lines -> {n_records} records per file')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--inputs', nargs='+', required=True, help='line-based files (.gz or plain), read in lockstep')
    parser.add_argument('--outputs', nargs='+', required=True, help='one .jsonl / .jsonl.gz per input')
    parser.add_argument('--group-size', type=int, default=3, help='lines per record (default 3)')
    parser.add_argument('--min-group', type=int, help='random group size lower bound (use with --max-group)')
    parser.add_argument('--max-group', type=int, help='random group size upper bound')
    parser.add_argument('--sep', nargs='+', default=['\n', '\n\n'],
                        help='separators between joined lines, one picked at random per join '
                             '(default: newline or blank line)')
    parser.add_argument('--max-records', type=int, help='stop after this many records')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    if len(args.inputs) != len(args.outputs):
        parser.error('--inputs and --outputs must have the same number of paths')
    if (args.min_group is None) != (args.max_group is None):
        parser.error('--min-group and --max-group must be given together')
    if args.min_group is not None and not 1 <= args.min_group <= args.max_group:
        parser.error('need 1 <= --min-group <= --max-group')
    if args.group_size < 1:
        parser.error('--group-size must be >= 1')
    convert(args)


if __name__ == '__main__':
    main()

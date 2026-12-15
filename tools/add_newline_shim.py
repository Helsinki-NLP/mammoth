#!/usr/bin/env python
"""Make an old tokenizer work with Mammoth's real newlines (issue #32, item 4).

Old tokenizers were trained on plain text in which line breaks inside a document were
written as the two characters `\\n` (and tabs as `\\t`), e.g. by
multisynt_to_docbitext.py. Mammoth now turns those escapes back into real newlines and
tabs before tokenizing, so an old tokenizer would get characters it never saw.

This tool adds a shim to the tokenizer.json:
- a normalizer step that writes real newlines and tabs back as `\\n` and `\\t`, so the
  tokenizer sees exactly what it was trained on;
- a decoder step that turns `\\n` and `\\t` in the output into real newlines and tabs.

The vocabulary, merges and token ids do not change, so models trained with the old
tokenizer keep working. Tokenizers from the current `mammoth_build_vocab` already learn
real newlines and are refused.

Usage:
    python tools/add_newline_shim.py --input old_tokenizer_dir --output new_tokenizer_dir
    python tools/add_newline_shim.py --input old/tokenizer.json --output new/tokenizer.json
"""

import argparse
import json
import os
import shutil

from tokenizers import Tokenizer

TOKENIZER_FILE = 'tokenizer.json'

ESCAPE_STEPS = [
    {'type': 'Replace', 'pattern': {'String': '\n'}, 'content': '\\n'},
    {'type': 'Replace', 'pattern': {'String': '\t'}, 'content': '\\t'},
]
# Fuse first, so an escape split over two tokens (`\` + `n`) is still found.
UNESCAPE_STEPS = [
    {'type': 'Fuse'},
    {'type': 'Replace', 'pattern': {'String': '\\n'}, 'content': '\n'},
    {'type': 'Replace', 'pattern': {'String': '\\t'}, 'content': '\t'},
]


def _steps(component, key):
    """The list of steps of a normalizer or decoder config (empty for None)."""
    if component is None:
        return []
    if component.get('type') == 'Sequence':
        return list(component[key])
    return [component]


def _splits_on_newlines(pre_tokenizer):
    """True if the pre-tokenizer splits text on newlines, as tokenizers from the new pipeline do."""
    for step in _steps(pre_tokenizer, 'pretokenizers'):
        if step.get('type') == 'Split':
            pattern = ''.join(step['pattern'].values())
            if '\n' in pattern or '\\n' in pattern:
                return True
    return False


def has_newline_shim(tokenizer):
    config = json.loads(tokenizer.to_str())
    return _steps(config['normalizer'], 'normalizers')[:len(ESCAPE_STEPS)] == ESCAPE_STEPS


def add_newline_shim(tokenizer):
    """Return a copy of `tokenizer` with the shim added; a tokenizer that has it is returned unchanged."""
    if has_newline_shim(tokenizer):
        return Tokenizer.from_str(tokenizer.to_str())
    config = json.loads(tokenizer.to_str())
    if _splits_on_newlines(config['pre_tokenizer']):
        raise ValueError(
            'this tokenizer already handles real newlines (its pre-tokenizer splits on them); '
            'it comes from the new mammoth_build_vocab and needs no shim'
        )
    # Escape before the old normalizer, so it sees the text as it did in training.
    config['normalizer'] = {
        'type': 'Sequence',
        'normalizers': ESCAPE_STEPS + _steps(config['normalizer'], 'normalizers'),
    }
    config['decoder'] = {
        'type': 'Sequence',
        'decoders': _steps(config['decoder'], 'decoders') + UNESCAPE_STEPS,
    }
    return Tokenizer.from_str(json.dumps(config))


def get_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input', required=True, help='old tokenizer: a tokenizer.json file or a directory with one')
    parser.add_argument(
        '--output', required=True,
        help='where to write: a file if --input is a file, a directory (with the other files copied) otherwise',
    )
    return parser


def main(argv=None):
    parser = get_parser()
    args = parser.parse_args(argv)
    if os.path.exists(args.output):
        parser.error(f'output "{args.output}" already exists')

    if os.path.isdir(args.input):
        in_file = os.path.join(args.input, TOKENIZER_FILE)
        out_file = os.path.join(args.output, TOKENIZER_FILE)
    else:
        in_file, out_file = args.input, args.output
    tokenizer = Tokenizer.from_file(in_file)
    if has_newline_shim(tokenizer):
        print(f'{in_file} already has the newline shim; writing an unchanged copy')
    shimmed = add_newline_shim(tokenizer)

    if os.path.isdir(args.input):
        shutil.copytree(args.input, args.output)
    elif os.path.dirname(args.output):
        os.makedirs(os.path.dirname(args.output), exist_ok=True)
    shimmed.save(out_file)
    print(f'wrote {out_file}')


if __name__ == '__main__':
    main()

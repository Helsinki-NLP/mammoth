This directory contains some legacy scripts not deemed worthy to install as part of the mammoth package.

`check_wheel_commands.sh` installs a built wheel into a fresh venv and runs every `mammoth_*` command with `--help`. The release workflow runs it before publishing to PyPI.

`add_newline_shim.py` adapts a tokenizer trained on plain text with escaped line breaks (`\n` as two characters) to Mammoth, which now gives tokenizers real newlines. Token ids do not change. See `docs/jsonl_input.md` (issue #32).

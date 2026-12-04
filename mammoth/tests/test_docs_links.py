"""Links from the docs to files in this repository point at files that exist.

Such links go to the main branch on GitHub, which only gets these files on release, so
``make linkcheck`` skips them (``linkcheck_ignore`` in docs/source/conf.py) and they are
checked against the checkout here instead.
"""
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
REPO_LINK = re.compile(r'https://github\.com/Helsinki-NLP/mammoth/(?:blob|tree)/main/([^\s)"\'#>`]+)')


def test_repo_links_exist():
    sources = [REPO_ROOT / 'README.md', REPO_ROOT / 'CONTRIBUTING.md',
               *(REPO_ROOT / 'docs' / 'source').rglob('*.md'),
               *(REPO_ROOT / 'docs' / 'source').rglob('*.rst'),
               *(REPO_ROOT / 'mammoth').rglob('*.py')]
    links = {(path.relative_to(REPO_ROOT), target)
             for path in sources if path.is_file()
             for target in REPO_LINK.findall(path.read_text())}
    assert links, 'no repository links found; has the URL pattern changed?'
    missing = sorted(f'{path}: {target}' for path, target in links
                     if not (REPO_ROOT / target.rstrip('/')).exists())
    assert not missing, 'links to files that do not exist:\n' + '\n'.join(missing)

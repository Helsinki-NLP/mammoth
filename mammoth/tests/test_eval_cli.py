"""Tests for the mammoth_eval command (mammoth/bin/eval.py)."""

import json

import pytest
import sacrebleu

from mammoth.bin.eval import main


def _write(tmp_path, name, lines):
    path = tmp_path / name
    path.write_text(''.join(f'{line}\n' for line in lines), encoding='utf-8')
    return str(path)


HYP_FI = ['kissa istui matolla', 'hei maailma']
REF_FI = ['kissa istui matolla', 'hei koko maailma']
HYP_DE = ['ganz falsch']
REF_DE = ['das ist richtig']


@pytest.fixture
def files(tmp_path):
    return {
        'hyp_fi': _write(tmp_path, 'hyp.fi', HYP_FI),
        'ref_fi': _write(tmp_path, 'ref.fi', REF_FI),
        'hyp_de': _write(tmp_path, 'hyp.de', HYP_DE),
        'ref_de': _write(tmp_path, 'ref.de', REF_DE),
    }


def test_single_pair_table(files, capsys):
    main(['--hyp', files['hyp_fi'], '--ref', files['ref_fi'], '--metrics', 'bleu', 'chrf'])
    out = capsys.readouterr().out
    assert 'hyp.fi' in out
    assert f"{sacrebleu.corpus_bleu(HYP_FI, [REF_FI]).score:.2f}" in out
    assert f"{sacrebleu.corpus_chrf(HYP_FI, [REF_FI]).score:.2f}" in out
    assert 'nrefs:1' in out  # signatures printed
    assert 'mean' not in out  # one pair: no mean row


def test_default_metrics_are_bleu_and_chrf(files, capsys):
    main(['--hyp', files['hyp_fi'], '--ref', files['ref_fi']])
    out = capsys.readouterr().out
    assert 'bleu' in out and 'chrf' in out


def test_multiple_pairs_and_json(files, tmp_path, capsys):
    json_path = tmp_path / 'scores.json'
    main(['--hyp', files['hyp_fi'], files['hyp_de'], '--ref', files['ref_fi'], files['ref_de'],
          '--names', 'en-fi', 'en-de', '--json', str(json_path)])
    out = capsys.readouterr().out
    assert 'en-fi' in out and 'en-de' in out and 'mean' in out

    data = json.loads(json_path.read_text())
    assert set(data['scores']) == {'en-fi', 'en-de'}
    fi = sacrebleu.corpus_chrf(HYP_FI, [REF_FI]).score
    de = sacrebleu.corpus_chrf(HYP_DE, [REF_DE]).score
    assert data['scores']['en-fi']['chrf'] == pytest.approx(fi)
    assert data['mean']['chrf'] == pytest.approx((fi + de) / 2)
    assert data['signatures']['bleu'].startswith('nrefs:1|')


def test_bleu_tokenize(files, capsys):
    main(['--hyp', files['hyp_fi'], '--ref', files['ref_fi'], '--metrics', 'bleu', '--bleu-tokenize', 'char'])
    assert 'tok:char' in capsys.readouterr().out


def test_line_count_mismatch(files, capsys):
    with pytest.raises(SystemExit) as exc:
        main(['--hyp', files['hyp_fi'], '--ref', files['ref_de']])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert '2 lines' in err and '1 lines' in err


def test_reference_required(files, capsys):
    with pytest.raises(SystemExit):
        main(['--hyp', files['hyp_fi'], '--metrics', 'bleu'])
    assert 'needs references' in capsys.readouterr().err


def test_file_count_mismatch(files, capsys):
    with pytest.raises(SystemExit):
        main(['--hyp', files['hyp_fi'], files['hyp_de'], '--ref', files['ref_fi']])
    assert '--ref' in capsys.readouterr().err


def test_unknown_metric(files):
    with pytest.raises(SystemExit):
        main(['--hyp', files['hyp_fi'], '--ref', files['ref_fi'], '--metrics', 'comet'])


def test_unknown_bleu_tokenizer(files):
    with pytest.raises(SystemExit):
        main(['--hyp', files['hyp_fi'], '--ref', files['ref_fi'], '--bleu-tokenize', 'nope'])

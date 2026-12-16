"""Tests for tools/analyze_train_log.py (training-log summary tool)."""
import importlib.util
from pathlib import Path

import pytest

_TOOL = Path(__file__).resolve().parents[2] / "tools" / "analyze_train_log.py"
spec = importlib.util.spec_from_file_location("analyze_train_log", _TOOL)
atl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(atl)


def _step(ts, gpu, step, xent, tflops=10.0, src=1000, tgt=1100, sec=100):
    return (
        f"[2026-10-25 {ts},000 1 GPU {gpu} INFO] : Step {step}/1000; acc: --; ppl: 1.0; "
        f"xent: {xent};  {tflops} TFLOP/s; {src}/{tgt} tok/s; 5 sents;    {sec} sec;"
    )


def _val(ts, gpu, step, task, bleu, chrf, xent, acc=50.0):
    return (
        f'[2026-10-25 {ts},000 1 GPU {gpu} INFO] {{"type": "validation", "step": {step}, '
        f'"perplexity": 2.0, "accuracy": {acc}, "crossentropy": {xent}, '
        f'"bleu/{task}": {bleu}, "bleu": {bleu}, "chrf/{task}": {chrf}, "chrf": {chrf}}}'
    )


def _lr(ts, gpu, name, stepped, lr):
    return f'[2026-10-25 {ts},000 1 GPU {gpu} INFO] Optimizer "{name}" has been stepped {stepped} times. LR {lr}'


LOG = "\n".join([
    "[2026-10-25 10:00:00,000 1  INFO] world_size = 4, queue_size = 120",
    _step("10:10:00", "0:0", 100, 6.0),
    _step("10:10:00", "0:1", 100, 8.0),
    _lr("10:10:00", "0:0", "encoder_0_all", 100, 1e-4),
    _lr("10:10:00", "0:0", "decoder_0_eus", 40, 4e-5),
    _val("10:20:00", "0:0", 100, "docmt_eng-tur", 10.0, 40.0, 3.0),
    _val("10:20:00", "0:1", 100, "docmt_eng-eus", 4.0, 30.0, 3.4),
    # 2 of 4 GPUs have no validation data: the mean must be over 2 tasks, not 4 ranks
    _step("10:30:00", "0:0", 200, 4.0, tflops=8.0, src=800, tgt=900, sec=200),
    _step("10:30:00", "0:1", 200, "nan"),
    _lr("10:30:00", "0:0", "encoder_0_all", 200, 3e-4),
    _lr("10:30:00", "0:0", "decoder_0_eus", 90, 2.9e-4),
    _val("10:40:00", "0:0", 200, "docmt_eng-tur", 12.0, 42.0, 2.8),
    _val("10:40:00", "0:1", 200, "docmt_eng-eus", 3.0, 29.0, 3.5),
    "[2026-10-25 10:40:01,000 1 GPU 0:0 INFO] Decreasing patience: 2/3",
    "[2026-10-25 10:40:02,000 1 GPU 0:0 INFO] Early stopping triggered at step 200",
    "[2026-10-25 10:40:03,000 1 GPU 0:0 INFO] Task: sentmt_eng-spa\tcount: 182\t0.5 %",
    "[2026-10-25 10:40:03,000 1 GPU 0:0 INFO] Task: sentmt_spa-eng\tcount: 158\t0.4 %",
    "[2026-10-25 10:40:09,000 1  INFO] Training complete, shutting down producers...",
])


@pytest.fixture
def run(tmp_path):
    p = tmp_path / "train.1.err"
    p.write_text(LOG + "\n")
    return atl.parse_log(p)


def test_meta(run):
    assert run.world_size == 4
    assert run.planned_steps == 1000
    assert run.last_step == 200
    assert run.status == "early_stopped"
    assert run.early_stop_step == 200
    assert run.wall_hours == pytest.approx(40 / 60 + 9 / 3600)


def test_train_curve_mean_over_gpus_and_nan_counted(run):
    assert run.train[100]["xent"] == pytest.approx(7.0)
    assert run.train[200]["xent"] == pytest.approx(4.0)  # nan excluded from mean
    assert run.nan_count == 1
    assert run.train[200]["tok_s"] == pytest.approx(1900)  # mean per GPU of src+tgt


def test_validation_mean_is_over_tasks_not_ranks(run):
    v = run.valid_mean(100)
    assert v["bleu"] == pytest.approx(7.0)
    assert v["chrf"] == pytest.approx(35.0)
    assert v["n_tasks"] == 2
    assert run.valid[200]["docmt_eng-eus"]["bleu"] == 3.0


def test_best_step_and_task_regressions(run):
    assert run.best_step("bleu") == 200  # mean 7.5 > 7.0
    regs = run.task_regressions("bleu")
    assert regs[0][0] == "docmt_eng-eus"
    assert regs[0][1] == pytest.approx(-1.0)


def test_lr_tracking(run):
    assert run.peak_lr == pytest.approx(3e-4)
    lr = run.lr_at_end()
    assert lr["max_frac_of_peak"] == pytest.approx(1.0)
    assert lr["min_steps"] == 90  # slowest component's own schedule position


def test_sampling_and_patience(run):
    assert run.task_counts["sentmt_eng-spa"] == 182
    assert run.patience_events == 1


def test_report_and_compare(run, tmp_path):
    text = atl.render_report(run)
    for needle in ["Validation curve", "Diagnosis", "early_stopped", "docmt_eng-eus"]:
        assert needle in text
    cmp = atl.render_comparison([run, run])
    assert "best mean BLEU" in cmp


def test_cli_writes_json(tmp_path, capsys):
    p = tmp_path / "train.2.err"
    p.write_text(LOG + "\n")
    out = tmp_path / "s.json"
    atl.main([str(p), "--json", str(out)])
    assert out.exists()
    assert "Diagnosis" in capsys.readouterr().out

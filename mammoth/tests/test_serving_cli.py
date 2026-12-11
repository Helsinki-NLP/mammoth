"""Mammoth server, step 4: the mammoth_serve command (without starting uvicorn)."""

import gzip

import pytest

from mammoth.bin import serve
from mammoth.tests.test_hf_modular import checkpoint  # noqa: F401  (fixture)

AVAILABLE = {"eng-spa": {"trained": True}, "deu-fra": {"trained": False}, "deu-spa": {"trained": True}}


def test_startup_tasks():
    assert serve.startup_tasks("trained", AVAILABLE) == ["deu-spa", "eng-spa"]
    assert serve.startup_tasks("all", AVAILABLE) == ["deu-fra", "deu-spa", "eng-spa"]
    assert serve.startup_tasks("none", AVAILABLE) == []
    assert serve.startup_tasks(" deu-fra, eng-spa ", AVAILABLE) == ["deu-fra", "eng-spa"]
    with pytest.raises(ValueError, match="Cannot serve.*spa-eng"):
        serve.startup_tasks("eng-spa,spa-eng", AVAILABLE)


def test_build_engine(checkpoint):
    ckpt, _, _ = checkpoint
    args = serve.get_parser().parse_args(["--model", str(ckpt), "--tasks", "eng-spa,deu-fra",
                                          "--device", "cpu", "--dtype", "bf16", "--num-beams", "2"])
    engine = serve.build_engine(args)
    assert sorted(engine.pool.loaded_tasks()) == ["deu-fra", "eng-spa"]
    assert engine.settings.num_beams == 2
    model = engine.pool.loaded_tasks()["deu-fra"].model
    assert all(p.dtype.is_floating_point and str(p.dtype) == "torch.bfloat16" for p in model.parameters())
    assert engine.translate("deu-fra", "deu5 deu6", max_new_tokens=3).split()[0].startswith("fra")

    args = serve.get_parser().parse_args(["--model", str(ckpt), "--device", "cpu"])
    assert sorted(serve.build_engine(args).pool.loaded_tasks()) == ["deu-spa", "eng-fra", "eng-spa"]


def test_main_reports_bad_tasks(checkpoint, monkeypatch, capsys):
    ckpt, _, _ = checkpoint
    monkeypatch.setattr("uvicorn.run", lambda *a, **k: pytest.fail("server must not start"))
    with pytest.raises(SystemExit):
        serve.main(["--model", str(ckpt), "--tasks", "spa-eng"])
    assert "Cannot serve" in capsys.readouterr().err


def test_main_starts_uvicorn(checkpoint, monkeypatch):
    ckpt, _, _ = checkpoint
    started = {}
    monkeypatch.setattr("uvicorn.run", lambda app, host, port: started.update(app=app, host=host, port=port))
    serve.main(["--model", str(ckpt), "--tasks", "none", "--port", "9999"])
    assert started["host"] == "127.0.0.1" and started["port"] == 9999
    assert {r.path for r in started["app"].routes} >= {"/api/languages", "/api/translate", "/api/tasks"}


def test_file_mode(checkpoint, monkeypatch, tmp_path):
    """--src-file translates a file line by line and exits; gzip in and out, empty and CRLF lines."""
    ckpt, _, _ = checkpoint
    monkeypatch.setattr("uvicorn.run", lambda *a, **k: pytest.fail("server must not start in file mode"))
    monkeypatch.setattr(serve, "CHUNK_LINES", 2)  # several chunks
    src = tmp_path / "in.txt.gz"
    with gzip.open(src, "wb") as f:
        f.write(b"deu5 deu6\r\n\r\ndeu7\ndeu5 deu6 deu7")  # no final newline
    out = tmp_path / "out.txt.gz"
    serve.main(["--model", str(ckpt), "--tasks", "deu-fra", "--device", "cpu", "--max-new-tokens", "3",
                "--src-file", str(src), "--output", str(out)])
    with gzip.open(out, "rt", encoding="utf-8") as f:
        lines = f.read().split("\n")
    assert lines[-1] == "" and len(lines[:-1]) == 4
    assert lines[1] == ""
    # Random weights: a translation may be empty, but its words are target-vocabulary words.
    assert all(w.startswith("fra") for line in lines[:-1] for w in line.split())


def test_file_mode_needs_one_task(checkpoint, capsys, tmp_path):
    ckpt, _, _ = checkpoint
    src = tmp_path / "in.txt"
    src.write_text("deu5\n")
    for tasks in ("trained", "deu-fra,eng-spa"):
        with pytest.raises(SystemExit):
            serve.main(["--model", str(ckpt), "--tasks", tasks, "--src-file", str(src)])
        assert "exactly one direction" in capsys.readouterr().err


def test_file_mode_flag_is_src_file(checkpoint, capsys, tmp_path):
    """--src is not accepted (not even as an abbreviation): elsewhere it means a source language."""
    ckpt, _, _ = checkpoint
    src = tmp_path / "in.txt"
    src.write_text("deu5\n")
    with pytest.raises(SystemExit):
        serve.get_parser().parse_args(["--model", str(ckpt), "--tasks", "deu-fra", "--src", str(src)])
    assert "unrecognized arguments: --src" in capsys.readouterr().err



def test_startup_tasks_downloaded():
    """The default: trained directions and requested ones, if their files are on disk."""
    downloaded = {"eng-spa", "deu-fra"}
    assert serve.startup_tasks("downloaded", AVAILABLE, downloaded) == ["eng-spa"]
    assert serve.startup_tasks("downloaded", AVAILABLE, downloaded, ("deu-fra", "deu-spa")) == ["deu-fra", "eng-spa"]
    assert serve.startup_tasks("downloaded", AVAILABLE) == []

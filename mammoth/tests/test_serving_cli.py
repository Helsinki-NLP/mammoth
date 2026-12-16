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


class _EchoEngine:
    """Returns each segment as its translation, so file-mode tests check only reading and writing."""

    def __init__(self):
        self.seen = []

    def translate(self, task, segments):
        self.seen.extend(segments)
        return list(segments)


@pytest.fixture
def echo_engine(monkeypatch):
    engine = _EchoEngine()
    monkeypatch.setattr(serve, "build_engine", lambda args: engine)
    return engine


def _file_mode(src, out, *flags):
    serve.main(["--model", "unused", "--tasks", "deu-fra", "--src-file", str(src), "--output", str(out), *flags])


def test_file_mode_unescapes_plain_text_and_escapes_the_output(echo_engine, tmp_path):
    """Plain text holds one document per line with \\n, \\t and \\\\ escaped, as in training data:
    the engine gets real characters, and the output is escaped again to stay line-aligned."""
    src = tmp_path / "in.txt"
    src.write_text("para one.\\n\\npara\\ttwo\nback\\\\slash\n\nlast", encoding="utf-8")
    out = tmp_path / "out.txt"
    _file_mode(src, out)
    assert echo_engine.seen == ["para one.\n\npara\ttwo", "back\\slash", "", "last"]
    assert out.read_text(encoding="utf-8") == "para one.\\n\\npara\\ttwo\nback\\\\slash\n\nlast\n"


def test_file_mode_reads_jsonl(echo_engine, tmp_path):
    src = tmp_path / "in.jsonl.gz"
    with gzip.open(src, "wt", encoding="utf-8") as f:
        f.write('{"text": "a.\\nb.", "id": 1}\n{"text": "c\\\\n"}\n')
    out = tmp_path / "out.txt"
    _file_mode(src, out)
    assert echo_engine.seen == ["a.\nb.", "c\\n"]  # JSONL is not unescaped
    assert out.read_text(encoding="utf-8") == "a.\\nb.\nc\\\\n\n"


def test_file_mode_jsonl_output(echo_engine, tmp_path):
    src = tmp_path / "in.txt"
    src.write_text("a.\\nb.\nc\n", encoding="utf-8")
    out = tmp_path / "out.jsonl"
    _file_mode(src, out, "--jsonl")
    assert out.read_text(encoding="utf-8") == '{"text": "a.\\nb."}\n{"text": "c"}\n'


def test_file_mode_stdin_is_plain_text(echo_engine, tmp_path, monkeypatch):
    stdin = tmp_path / "stdin.txt"
    stdin.write_text("a.\\nb.\r\n", encoding="utf-8")
    with open(stdin, encoding="utf-8") as f:  # a real file: open_text reopens stdin by fileno
        monkeypatch.setattr("sys.stdin", f)
        _file_mode("-", out := tmp_path / "out.txt")
    assert echo_engine.seen == ["a.\nb."]
    assert out.read_text(encoding="utf-8") == "a.\\nb.\n"

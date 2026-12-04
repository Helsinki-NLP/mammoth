"""Mammoth server, step 1: model sources + ComponentPool.

Uses the three-task checkpoint of test_hf_modular (eng-spa, eng-fra, deu-spa sharing
stacks) served three ways — straight from the training checkpoint, from its modular HF
export, and from its --single-artifact bundle — plus a standalone single-task export, and
checks that pooled models reproduce the reference model exactly in fp32,
that shared components are loaded once and shared in memory, and that zero-shot
directions are served like trained ones.
"""

import json
import shutil

import pytest
import torch

from mammoth.hf_integration.to_hf.convert_mammoth_to_hf import convert, convert_multi_task_artifact
from mammoth.serving import (
    ArtifactSource, CheckpointSource, ComponentPool, HFSource, default_path, open_source,
)
from mammoth.tests.test_hf_modular import (  # noqa: F401  (fixtures)
    PREFIX, TASKS, VOCAB_SIZES, _logits, _reference, checkpoint, modular_dir,
)


@pytest.fixture(scope="module")
def bundle_dir(checkpoint, tmp_path_factory):
    ckpt, _, _ = checkpoint
    out = tmp_path_factory.mktemp("bundle")
    convert_multi_task_artifact(str(ckpt), str(out))
    return out


@pytest.fixture(scope="module")
def standalone_dir(checkpoint, tmp_path_factory):
    ckpt, _, _ = checkpoint
    out = tmp_path_factory.mktemp("standalone")
    convert(str(ckpt), PREFIX, "eng", "spa", str(out))
    return out


class _CountingSource:
    """Wraps a source and counts component reads."""

    def __init__(self, source):
        self.source, self.manifest, self.reads = source, source.manifest, []

    def load_component(self, name):
        self.reads.append(name)
        return self.source.load_component(name)

    def load_tokenizer(self, side, lang):
        return self.source.load_tokenizer(side, lang)


@pytest.fixture(params=["checkpoint", "modular", "bundle"])
def source(request, checkpoint, modular_dir, bundle_dir):
    ckpt, _, _ = checkpoint
    return open_source(str({"checkpoint": ckpt, "modular": modular_dir, "bundle": bundle_dir}[request.param]))


def test_open_source_detects_format(checkpoint, modular_dir, bundle_dir, standalone_dir):
    ckpt, _, _ = checkpoint
    assert isinstance(open_source(str(ckpt)), CheckpointSource)
    assert isinstance(open_source(str(modular_dir)), HFSource)
    assert isinstance(open_source(str(bundle_dir)), ArtifactSource)
    assert isinstance(open_source(str(standalone_dir)), ArtifactSource)


def test_sources_agree(checkpoint, modular_dir):
    """A checkpoint describes itself exactly like its modular export (minus file entries)."""
    ckpt, _, _ = checkpoint
    from_ckpt, from_hf = CheckpointSource(str(ckpt)), HFSource(str(modular_dir))
    for key in ("architecture", "tokenizers", "tasks"):
        assert from_ckpt.manifest[key] == from_hf.manifest[key]
    assert from_ckpt.manifest["components"].keys() == from_hf.manifest["components"].keys()
    for name in from_hf.manifest["components"]:
        a, b = from_ckpt.load_component(name), from_hf.load_component(name)
        assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    for side, lang in (("src", "eng"), ("tgt", "fra")):
        text = "eng5 eng6" if side == "src" else "fra5 fra6"
        assert (from_ckpt.load_tokenizer(side, lang)(text)["input_ids"]
                == from_hf.load_tokenizer(side, lang)(text)["input_ids"])


def test_available_tasks(source):
    pool = ComponentPool(source)
    tasks = pool.available_tasks()
    assert set(tasks) == {"eng-spa", "eng-fra", "deu-spa", "deu-fra"}
    assert tasks["deu-fra"] == dict(src="deu", tgt="fra", encoder=["deu", "all"],
                                    decoder=["fra", "all"], trained=False)
    assert all(tasks[t]["trained"] for t in TASKS)


@pytest.mark.parametrize("task", sorted(TASKS) + ["deu-fra"])
def test_exact_match(checkpoint, source, task):
    """Pooled models — trained and zero-shot — equal the model plugged from original modules."""
    _, opts, modules = checkpoint
    pool = ComponentPool(source)
    for t in sorted(TASKS) + ["deu-fra"]:  # load everything, so the task is built from a busy pool
        pool.add_task(t)
    loaded = pool.tasks[task]
    src, tgt = task.split("-")
    ref = _reference(opts, modules, src, tgt, loaded.spec["encoder"], loaded.spec["decoder"])
    assert torch.equal(_logits(loaded.model, src, tgt), _logits(ref, src, tgt))
    assert loaded.trained == (task in TASKS)
    assert len(loaded.src_tokenizer) == VOCAB_SIZES[("src", src)]
    assert len(loaded.tgt_tokenizer) == VOCAB_SIZES[("tgt", tgt)]


def test_components_loaded_once_and_shared(source):
    counting = _CountingSource(source)
    pool = ComponentPool(counting)
    a, b = pool.add_task("eng-spa"), pool.add_task("eng-fra")
    pool.add_task("deu-spa")
    assert pool.add_task("eng-spa") is a  # already loaded: no-op
    assert len(counting.reads) == len(set(counting.reads)) == 14  # 24 without sharing

    assert a.model.encoder.stacks[0] is b.model.encoder.stacks[0]  # enc__0__eng
    assert a.model.encoder.token_emb is b.model.encoder.token_emb  # src_emb__eng
    assert a.model.decoder.stacks[1] is pool.tasks["deu-spa"].model.decoder.stacks[1]  # dec__1__all
    assert a.model.decoder.stacks[0] is not b.model.decoder.stacks[0]  # spa vs fra
    assert pool.loaded_components()["enc__1__all"] == ["deu-spa", "eng-fra", "eng-spa"]

    # Zero-shot deu-fra needs nothing new: every component is already in the pool.
    pool.add_task("deu-fra")
    assert len(counting.reads) == 14


def test_remove_frees_unused_components(source):
    pool = ComponentPool(source)
    for t in ("eng-spa", "eng-fra", "deu-spa"):
        pool.add_task(t)
    pool.remove_task("eng-spa")
    comps = pool.loaded_components()
    assert comps["enc__0__eng"] == ["eng-fra"]  # still used
    assert comps["dec__0__spa"] == ["deu-spa"]
    pool.remove_task("eng-fra")
    comps = pool.loaded_components()
    assert not any("eng" in name or "fra" in name for name in comps)
    assert set(pool._tokenizers) == {("src", "deu"), ("tgt", "spa")}
    with pytest.raises(KeyError):
        pool.remove_task("eng-fra")


def test_unservable_directions(source):
    pool = ComponentPool(source)
    with pytest.raises(ValueError, match="never a source language"):
        pool.add_task("spa-eng")
    with pytest.raises(ValueError, match="src-tgt"):
        pool.add_task("engspa")
    assert pool.tasks == {} and pool.loaded_components() == {}


def test_default_path_prefers_most_used():
    manifest = {"tasks": {
        "a": dict(src="eng", tgt="x", encoder=["eng", "b"], decoder=[]),
        "b": dict(src="eng", tgt="y", encoder=["eng", "a"], decoder=[]),
        "c": dict(src="eng", tgt="z", encoder=["eng", "b"], decoder=[]),
        "d": dict(src="deu", tgt="x", encoder=["deu", "b"], decoder=[]),
        "e": dict(src="deu", tgt="y", encoder=["deu", "a"], decoder=[]),
    }}
    assert default_path(manifest, "src", "eng") == ["eng", "b"]  # used by 2 tasks
    assert default_path(manifest, "src", "deu") == ["deu", "a"]  # tie → alphabetical


def test_generate(source):
    loaded = ComponentPool(source).add_task("deu-fra")
    inputs = loaded.src_tokenizer(["deu5 deu6 deu7"], return_tensors="pt")
    inputs.pop("token_type_ids", None)
    out = loaded.model.generate(**inputs, max_new_tokens=5, num_beams=2)
    assert out.shape[0] == 1 and out.max().item() < VOCAB_SIZES[("tgt", "fra")]


def test_standalone_model(checkpoint, standalone_dir):
    """A standalone single-task export serves its one direction, exactly."""
    _, opts, modules = checkpoint
    pool = ComponentPool(open_source(str(standalone_dir)))
    assert pool.available_tasks() == {"eng-spa": dict(src="eng", tgt="spa", encoder=["eng", "all"],
                                                      decoder=["spa", "all"], trained=True)}
    loaded = pool.add_task("eng-spa")
    ref = _reference(opts, modules, "eng", "spa", ["eng", "all"], ["spa", "all"])
    assert torch.equal(_logits(loaded.model, "eng", "spa"), _logits(ref, "eng", "spa"))

    # The fixture frame predates post_emb_norm_scope, so its norms are per component (path).
    assert json.loads((standalone_dir / "config.json").read_text())["post_emb_norm_scope"] == "component"
    assert open_source(str(standalone_dir))._norm_owner == {"src": "wrapper", "tgt": "wrapper"}


def test_recorded_norm_scope_is_used(bundle_dir, tmp_path):
    """post_emb_norm_scope in config.json decides where the norm goes."""
    assert open_source(str(bundle_dir))._norm_owner == {"src": "wrapper", "tgt": "wrapper"}
    bundle = tmp_path / "bundle"
    shutil.copytree(bundle_dir, bundle)
    config = json.loads((bundle / "config.json").read_text())
    for t in config["tasks"].values():
        t["post_emb_norm_scope"] = "language"
    (bundle / "config.json").write_text(json.dumps(config))
    source = open_source(str(bundle))
    assert source._norm_owner == {"src": "emb", "tgt": "emb"}
    assert "post_emb_norm.weight" in source.load_component("src_emb__eng")
    assert source.load_component("enc_wrapper__eng__all") == {}

    config["tasks"]["eng-fra"]["post_emb_norm_scope"] = "component"
    (bundle / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="disagree"):
        open_source(str(bundle))



def _copy_matching(src_dir, dst_dir, patterns):
    """Copy the files of src_dir matching any of the patterns, as a partial download does."""
    import fnmatch
    for path in src_dir.rglob("*"):
        rel = path.relative_to(src_dir).as_posix()
        if path.is_file() and any(fnmatch.fnmatch(rel, p) for p in patterns):
            (dst_dir / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(path, dst_dir / rel)


@pytest.fixture
def partial_dir(modular_dir, tmp_path):
    """A modular folder holding only the files of eng-spa, as mammoth_download --task eng-spa leaves it."""
    from mammoth.hf_integration.to_hf.mammoth_hub import modular_file_patterns
    manifest = json.loads((modular_dir / "config.json").read_text())
    out = tmp_path / "partial"
    out.mkdir()
    _copy_matching(modular_dir, out, modular_file_patterns(manifest, task="eng-spa"))
    return out


def test_partial_download_without_record(partial_dir):
    """Only directions whose files are on disk count as downloaded; others cannot be fetched."""
    source = open_source(str(partial_dir))
    assert not source.can_download and source.downloaded_directions == ()
    pool = ComponentPool(source)
    assert pool.downloaded_tasks() == {"eng-spa"}
    assert len(pool.available_tasks()) == 4  # every direction is still listed
    with pytest.raises(FileNotFoundError, match="mammoth_download"):
        pool.add_task("deu-fra")
    assert pool.loaded_tasks() == {}  # a failed load leaves the pool as it was
    pool.add_task("eng-spa")


def test_partial_download_fetches_missing_files(partial_dir, modular_dir, monkeypatch):
    """With a download record, loading a direction downloads its missing files into the folder."""
    from mammoth.hf_integration.to_hf.model_downloader import add_to_record, read_record
    add_to_record(str(partial_dir), "org/model", "abc123", "eng-spa")
    calls = []

    def fake_snapshot_download(repo_id, revision, local_dir, allow_patterns):
        calls.append((repo_id, revision, local_dir))
        _copy_matching(modular_dir, partial_dir, allow_patterns)
    monkeypatch.setattr("mammoth.serving.sources.snapshot_download", fake_snapshot_download)

    source = open_source(str(partial_dir))
    assert source.can_download and source.downloaded_directions == ("eng-spa",)
    pool = ComponentPool(source)
    pool.add_task("deu-fra")
    assert calls and all(c == ("org/model", "abc123", str(partial_dir)) for c in calls)
    assert pool.downloaded_tasks() == {"eng-spa", "deu-fra", "eng-fra", "deu-spa"}
    source.record_download("deu-fra")
    assert read_record(str(partial_dir))["directions"] == ["eng-spa", "deu-fra"]


def test_partial_bundle(bundle_dir, tmp_path):
    """A bundle with some task files missing: components come from the task files present."""
    bundle = tmp_path / "bundle"
    shutil.copytree(bundle_dir, bundle)
    for task in ("eng-spa", "eng-fra"):  # leaves deu-spa
        (bundle / f"{task}.safetensors").unlink()
        shutil.rmtree(bundle / f"{task}_src_tokenizer")
        shutil.rmtree(bundle / f"{task}_tgt_tokenizer")
    pool = ComponentPool(open_source(str(bundle)))
    assert pool.downloaded_tasks() == {"deu-spa"}
    # dec__1__all was first seen in eng-spa's file; it is read from deu-spa's instead.
    pool.add_task("deu-spa")

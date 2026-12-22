"""Analysis on an earlier preprocessing keeps that run's records (motion, noise, scanner, tracts)."""
import json
from types import SimpleNamespace

from dmriplat.workflow import engine


def _folder(tmp_path):
    pre = tmp_path / "PREPROCESSED" / "a_preproc.nii.gz"
    pre.parent.mkdir()
    pre.write_bytes(b"x")
    for f in ("raw_import.json", "eddy.json", "noise.nii.gz"):
        (tmp_path / f).write_text("{}")
    rec = {"input": "/scanner/a.nii.gz", "timings_s": {"eddy": 9}, "steps": {
        "import": {"report": str(tmp_path / "raw_import.json"), "ok": True},
        "eddy": {"report": str(tmp_path / "eddy.json")}, "denoise": {"noise": str(tmp_path / "noise.nii.gz")},
        "tractseg": {"dir": str(tmp_path / "gone")}, "tensor": {"FA": "old"}}}
    (tmp_path / "pipeline.json").write_text(json.dumps(rec))
    return pre


def _module(name, stage, run):
    return SimpleNamespace(name=name, title=name, stage=stage, run=run, requires=(), optional=(), cache=False)


def test_earlier_records_only_for_the_same_series(tmp_path):
    pre = _folder(tmp_path)
    st = engine.earlier_records(tmp_path, pre)["steps"]
    assert {"import", "eddy", "denoise"} <= set(st) and "tractseg" not in st       # its files are gone
    other = tmp_path / "other.nii.gz"
    other.write_bytes(b"y")
    assert engine.earlier_records(tmp_path, other) == {}
    assert engine.earlier_records(tmp_path / "new", pre) == {}


def test_report_sees_the_earlier_records(tmp_path, monkeypatch):
    pre, seen = _folder(tmp_path), {}

    def imp(ctx):
        ctx.steps["import"] = {"report": "processed copy", "ok": True}

    def tensor(ctx):
        ctx.steps["tensor"] = {"FA": "new"}

    def report(ctx):
        seen.update(ctx.steps)
    mods = [_module("import", "input", imp), _module("tensor", "post", tensor), _module("qa.report", "post", report)]
    monkeypatch.setattr(engine, "plan", lambda wf, inputs: [(m, {}) for m in mods])
    s = engine.run_workflow({"name": "t", "steps": []}, {"dwi": str(pre)}, tmp_path, log=lambda *a: None)
    assert seen["import"]["report"].endswith("raw_import.json") and "eddy" in seen and "denoise" in seen
    assert seen["tensor"] == {"FA": "new"}
    assert s["preprocessing_from"] == "/scanner/a.nii.gz" and s["timings_s"]["eddy"] == 9
    # a second analysis on top still knows the scanner's series
    s = engine.run_workflow({"name": "t", "steps": []}, {"dwi": str(pre)}, tmp_path, log=lambda *a: None)
    assert s["preprocessing_from"] == "/scanner/a.nii.gz" and "eddy" in s["steps"]


def test_new_preprocessing_starts_clean(tmp_path, monkeypatch):
    pre, seen = _folder(tmp_path), {}
    mods = [_module("eddy", "pre", lambda ctx: seen.update(ctx.steps))]
    monkeypatch.setattr(engine, "plan", lambda wf, inputs: [(m, {}) for m in mods])
    engine.run_workflow({"name": "t", "steps": []}, {"dwi": str(pre)}, tmp_path, log=lambda *a: None)
    assert seen == {}

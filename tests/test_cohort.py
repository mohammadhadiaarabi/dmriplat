"""Study workspace (dmriplat.cohort): metadata matching, automatic status, cohort outliers, decisions."""

import json
from pathlib import Path

import pytest

from dmriplat.cohort import (cohort, export_rows, import_metadata, match_metadata, read_table, robust_z,
                             set_decision, split_id)
from dmriplat.gui.server import Workspace


def _fake_scan(root: Path, sid: str, motion=1.0, fa=0.45, snr=25.0, qa_fail=False, shells=(0, 1000)):
    out = root / "subjects" / sid
    (out / "work").mkdir(parents=True)
    rep = {}
    for name, data in {
        "import": {"acquisition": {"metadata": {"Manufacturer": "Siemens", "ManufacturersModelName": "Prisma",
                                                "MagneticFieldStrength": 3}},
                   "gradients": {"shells": [{"b": b, "count": 6 if b == 0 else 64} for b in shells]},
                   "image": {"voxel_sizes_mm": [2.0, 2.0, 2.0]}, "gradient_check": {"status": "ok"}},
        "eddy": {"motion": {"max_translation_mm": motion, "max_rotation_deg": 0.5,
                            "mean_framewise_displacement_mm": motion / 4}, "outliers": {"percent_of_dw_slices": 0.5}},
        "tensor": {"FA_median_brain": fa, "MD_median_white_matter_mm2_s": 7e-4, "residual_rms_median": 0.04},
        "sdc": {"agreement_before": 0.7, "agreement_after": 0.95, "reverse": "x"},
    }.items():
        p = out / "work" / f"{name}.json"
        p.write_text(json.dumps(data))
        rep[name] = {"report": str(p)}
    (out / "pipeline.json").write_text(json.dumps({"steps": rep, "total_minutes": 20, "qa_report": str(out / "QA_report.html")}))
    (out / "qa_checks.json").write_text(json.dumps({
        "checks": [{"ok": not qa_fail, "label": "Head motion", "value": f"max {motion} mm"}],
        "metrics": {"snr_b0": snr}, "brain_volume_ml": 1300}))
    return out


@pytest.fixture
def ws(tmp_path):
    w = Workspace(tmp_path / "ws")
    subs = {}
    for i in range(1, 11):
        sid = f"sub-{i:02d}"
        _fake_scan(w.root, sid, motion=1.0 + 0.05 * i, fa=0.45 + 0.002 * i, snr=25 + 0.3 * i)
        subs[sid] = {"id": sid, "dwi": str(w.root / f"{sid}.nii.gz"), "t1": "t1.nii.gz", "reverse": "pa.nii.gz"}
    _fake_scan(w.root, "sub-11", motion=1.2, fa=0.20)                 # unusual FA for the cohort
    subs["sub-11"] = {"id": "sub-11", "dwi": "x.nii.gz"}
    _fake_scan(w.root, "sub-12", motion=4.0, qa_fail=True)            # a failed QA check
    subs["sub-12"] = {"id": "sub-12", "dwi": "x.nii.gz", "t1": "t1.nii.gz"}
    subs["sub-13"] = {"id": "sub-13", "dwi": "x.nii.gz"}              # failed run, no result
    subs["sub-14"] = {"id": "sub-14", "dwi": "x.nii.gz"}              # never run
    w.update(lambda d: (d["subjects"].update(subs),
                        d["jobs"].update({"j1": {"id": "j1", "subject": "sub-13", "status": "failed", "returncode": 1,
                                                 "created": 1, "finished": 2}})))
    return w


def test_split_id():
    assert split_id("sub-01_ses-pre") == ("01", "pre")
    assert split_id("sub-CON01") == ("CON01", "")
    assert split_id("P7") == ("P7", "")


def test_status_outliers_and_counts(ws):
    c = cohort(ws)
    by = {r["scan"]: r for r in c["rows"]}
    assert by["sub-01"]["auto_status"] == "pass"
    assert by["sub-11"]["auto_status"] == "review" and any("FA" in f for f in by["sub-11"]["cohort_flags"])
    assert by["sub-12"]["auto_status"] == "review" and by["sub-12"]["qa_flags"]
    assert by["sub-13"]["auto_status"] == "failed"
    assert by["sub-14"]["auto_status"] == "not processed"
    s = c["summary"]
    assert (s["scans"], s["processed"], s["failed"], s["not_processed"]) == (14, 12, 1, 1)
    assert s["missing_t1"] == 3 and s["missing_distortion_scan"] == 4
    assert c["protocols"][0]["shells"] == "0/1000"


def test_decisions_keep_history_and_define_the_sample(ws):
    set_decision(ws, "sub-12", "exclude", "motion", "AA")
    set_decision(ws, "sub-11", "review", "check the mask", "AA")
    d = set_decision(ws, "sub-11", "accept", "mask fine", "BB")
    assert d["decision"] == "accept" and d["history"][0]["decision"] == "review"
    c = cohort(ws)
    by = {r["scan"]: r for r in c["rows"]}
    assert by["sub-11"]["in_sample"] and not by["sub-12"]["in_sample"] and not by["sub-13"]["in_sample"]
    assert c["summary"]["analysis_sample"] == 11 and c["summary"]["excluded"] == 1
    with pytest.raises(ValueError):
        set_decision(ws, "sub-01", "maybe")
    cols, rows = export_rows(c, sample_only=True)
    assert len(rows) == 11 and "decision_note" in cols


def test_metadata_matching_reports_problems(ws):
    text = ("participant_id\tgroup\tage\n"
            "sub-01\tcontrol\t52\n"
            "02\tpatient\t61\n"          # no 'sub-' prefix
            "3\tpatient\t55\n"           # number only: matched, but listed for checking
            "sub-01\tcontrol\t53\n"      # duplicate
            "sub-99\tcontrol\t40\n")     # no scan
    rep = import_metadata(ws, text, "participants.tsv")
    assert rep["id_column"] == "participant_id" and rep["n_matched"] == 3
    assert rep["duplicate_rows"][0]["row"] == 5
    assert [r["participant"] for r in rep["rows_without_scan"]] == ["sub-99"]
    assert rep["matched_by_number"] == [{"scan": "sub-03", "row_id": "3"}]
    by = {r["scan"]: r for r in cohort(ws)["rows"]}
    assert by["sub-01"]["metadata"] == {"group": "control", "age": "52"}
    assert by["sub-02"]["metadata"]["group"] == "patient"


def test_sessions_and_csv():
    cols, rows = read_table("subject,session,group\nCON01,pre,1\nCON01,post,1\n")
    m = match_metadata(["sub-CON01_ses-pre", "sub-CON01_ses-post", "sub-CON02_ses-pre"], cols, rows)
    assert m["session_column"] == "session" and set(m["matched"]) == {"sub-CON01_ses-pre", "sub-CON01_ses-post"}
    assert m["scans_without_metadata"] == ["sub-CON02_ses-pre"]


def test_robust_z():
    z = robust_z([1.0, 1.1, 0.9, 1.0, 5.0, None])
    assert z[4] > 3.5 and z[5] is None

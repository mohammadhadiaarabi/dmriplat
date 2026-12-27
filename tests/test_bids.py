"""Saving scans as a BIDS dataset: names, nothing overwritten, no personal data, values unchanged."""
import json

import nibabel as nib
import numpy as np
import pytest

from dmriplat.batch import discover
from dmriplat.bids import BidsError, save_bids, split_id

quiet = {"log": lambda m: None}


def image(path, shape, b=None, **meta):
    path.parent.mkdir(parents=True, exist_ok=True)
    img = nib.Nifti1Image(np.random.default_rng(0).integers(0, 900, shape).astype(np.int16), np.diag([-2, 2, 2, 1]))
    img.header.set_slope_inter(2.0, 1.0)
    img.header["descrip"] = b"Time=101112"
    nib.save(img, path)
    base = path.name.split(".")[0]
    (path.parent / f"{base}.json").write_text(json.dumps({**meta, "InstitutionName": "Secret Hospital", "PatientName": "DOE"}))
    if b is not None:
        v = np.zeros((3, len(b)))
        v[0, np.asarray(b) > 50] = 1
        np.savetxt(path.parent / f"{base}.bval", np.asarray(b, float)[None], fmt="%g")
        np.savetxt(path.parent / f"{base}.bvec", v, fmt="%g")
    return str(path)


@pytest.fixture
def scan(tmp_path):
    d = tmp_path / "in"
    return {"dwi": image(d / "a.nii.gz", (6, 6, 5, 8), [0] + [1000] * 7, PhaseEncodingDirection="j-", TotalReadoutTime=0.05),
            "reverse": image(d / "r.nii.gz", (6, 6, 5, 2), [0, 0], PhaseEncodingDirection="j", TotalReadoutTime=0.05),
            "t1": image(d / "t.nii.gz", (9, 9, 9), EchoTime=0.003, TotalReadoutTime=190)}


def names(r):
    return sorted(f.replace("\\", "/").split("/")[-1] for f in r["files"] if f.endswith(".nii.gz"))


def test_two_visits_and_a_second_person(scan, tmp_path):
    root = tmp_path / "study"
    r = save_bids(scan, root, "sub-01", "1", **quiet)
    assert names(r) == ["sub-01_ses-1_T1w.nii.gz", "sub-01_ses-1_dir-AP_dwi.nii.gz", "sub-01_ses-1_dir-PA_epi.nii.gz"]
    f = root / "sub-01/ses-1"
    a, b = nib.load(scan["dwi"]), nib.load(f / "dwi/sub-01_ses-1_dir-AP_dwi.nii.gz")
    np.testing.assert_array_equal(a.get_fdata(), b.get_fdata())
    np.testing.assert_array_equal(a.affine, b.affine)
    assert b.header["descrip"].tobytes().strip(b"\0") == b""
    e = json.loads((f / "fmap/sub-01_ses-1_dir-PA_epi.json").read_text())
    assert (root / "sub-01" / e["IntendedFor"]).exists() and e["TotalReadoutTime"] == 0.05
    assert not list((f / "fmap").glob("*.bval"))
    assert "TotalReadoutTime" not in json.loads((f / "anat/sub-01_ses-1_T1w.json").read_text())
    for j in root.rglob("*.json"):
        assert "Secret" not in j.read_text() and "DOE" not in j.read_text()
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    with pytest.raises(BidsError, match="already in this BIDS dataset"):
        save_bids(scan, root, "01", "1", **quiet)
    with pytest.raises(BidsError, match="with sessions"):
        save_bids(scan, root, "01", "", **quiet)
    assert before == {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    (root / "participants.tsv").write_text("age\tparticipant_id\n30\tsub-01")         # edited by the user
    save_bids(scan, root, "01", "2", **quiet)
    save_bids(scan, root, "02", "1", **quiet)
    assert (root / "participants.tsv").read_text() == "age\tparticipant_id\n30\tsub-01\nn/a\tsub-02\n"
    assert not list(root.glob(".writing*"))
    got = discover(root)                                                              # dmriplat reads it back
    assert len(got) == 3 and all(s.reverse and s.t1 for s in got)


def test_reverse_series_with_directions_and_rows_of_directions(scan, tmp_path):
    scan["reverse"] = image(tmp_path / "in/full.nii.gz", (6, 6, 5, 8), [0] + [1000] * 7, PhaseEncodingDirection="j")
    v = np.loadtxt(tmp_path / "in/a.bvec")
    np.savetxt(tmp_path / "in/a.bvec", v.T, fmt="%g")
    r = save_bids(scan, tmp_path / "s", "x_1", **quiet)
    assert names(r) == ["sub-x1_T1w.nii.gz", "sub-x1_dir-AP_dwi.nii.gz", "sub-x1_dir-PA_dwi.nii.gz"]
    assert np.loadtxt(tmp_path / "s/sub-x1/dwi/sub-x1_dir-AP_dwi.bvec").shape == (3, 8)


def test_field_map(scan, tmp_path):
    del scan["reverse"]
    scan["fieldmap"] = image(tmp_path / "in/ph.nii.gz", (6, 6, 5), EchoTime1=0.004, EchoTime2=0.006)
    scan["fieldmap_magnitude"] = image(tmp_path / "in/m.nii.gz", (6, 6, 5), EchoTime=0.004)
    assert {"sub-1_phasediff.nii.gz", "sub-1_magnitude1.nii.gz"} < set(names(save_bids(scan, tmp_path / "s", "1", **quiet)))
    scan["fieldmap"] = image(tmp_path / "in/ph2.nii.gz", (6, 6, 5))
    r = save_bids(scan, tmp_path / "s", "2", **quiet)
    assert "sub-2_phasediff.nii.gz" not in names(r) and "field map is not" in r["notes"][0]


def test_wrong_folders_and_ids_leave_nothing_behind(scan, tmp_path):
    full = tmp_path / "holiday"
    full.mkdir()
    (full / "photo.jpg").write_text("x")
    with pytest.raises(BidsError, match="not a BIDS dataset"):
        save_bids(scan, full, "1", **quiet)
    assert [p.name for p in full.iterdir()] == ["photo.jpg"]
    with pytest.raises(BidsError, match="subject ID"):
        save_bids(scan, tmp_path / "s", "__", **quiet)
    (tmp_path / "in/a.bval").unlink()
    with pytest.raises(BidsError, match="bval"):
        save_bids(scan, tmp_path / "s", "1", **quiet)
    assert not (tmp_path / "s").exists()
    assert split_id("sub-CON01_ses-preop") == ("CON01", "preop") and split_id("patient_1") == ("patient1", "")

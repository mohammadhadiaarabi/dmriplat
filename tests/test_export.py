"""Export for analysis elsewhere (dmriplat.export): maps in MNI space, CSV tables."""

import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from dmriplat.export import (ScanToMNI, bids_prefix, column_name, export_study, mni_grid, region_means, scan_maps,
                             t1_route)
from dmriplat.gui.server import Workspace
from dmriplat.nonlinear import Warp
from dmriplat.t1seg import save_warp

from test_cohort import _fake_scan

# diffusion grid: 2.5 mm, oblique (rotated about z), covering the MNI box
DWI_AFF = np.array([[2.5 * np.cos(0.1), -2.5 * np.sin(0.1), 0, -110.0],
                    [2.5 * np.sin(0.1), 2.5 * np.cos(0.1), 0, -140.0],
                    [0, 0, 2.5, -80.0], [0, 0, 0, 1.0]])
DWI_SHAPE = (100, 110, 90)
COEF = np.array([0.002, -0.001, 0.003])


def _rigid(shift):
    T = np.eye(4)
    c, s = np.cos(0.05), np.sin(0.05)
    T[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    T[:3, 3] = shift
    return T


def _linear_map(aff, shape, offset=0.5):
    """A map that is a linear function of diffusion-space world coordinates: trilinear
    interpolation reproduces it exactly, so warped values can be checked against the formula."""
    ijk = np.indices(shape, dtype=float).reshape(3, -1).T
    w = ijk @ aff[:3, :3].T + aff[:3, 3]
    return (offset + w @ COEF).reshape(shape).astype(np.float32)


def _add_maps_and_route(out: Path, shift=(0.0, 0.0, 0.0), scale=1.0, offset=0.5, disp=(0.0, 0.0, 0.0)):
    td = out / "TENSOR"
    td.mkdir()
    fa = _linear_map(DWI_AFF, DWI_SHAPE, offset)
    paths = {}
    for k, a in (("FA", fa), ("MD", fa * 1e-3), ("mask", np.ones(DWI_SHAPE, np.uint8))):
        p = td / f"scan_{k}.nii.gz"
        nib.save(nib.Nifti1Image(a, DWI_AFF), str(p))
        paths[k] = str(p)
    pj = json.loads((out / "pipeline.json").read_text())
    pj["steps"]["tensor"].update(paths)
    (out / "pipeline.json").write_text(json.dumps(pj))
    t1d = out / "CONNECTOME" / "T1"
    t1d.mkdir(parents=True)
    A = np.diag([scale, scale, scale, 1.0])          # template → T1: affine part of the warp
    A[:3, 3] = [3.0, -2.0, 1.5]
    g = np.diag([4.0, 4.0, 4.0, 1.0])
    g[:3, 3] = [-100, -136, -74]
    u = np.broadcast_to(np.asarray(disp, float)[:, None, None, None], (3, 52, 60, 50)).copy()   # nonlinear part: a constant displacement
    save_warp(Warp(A, u, g, []), t1d / "T1w_template_warp.npz")
    np.savetxt(t1d / "T1w_to_dwi_world.txt", _rigid(shift))
    return A, _rigid(shift)


@pytest.fixture
def ws(tmp_path):
    w = Workspace(tmp_path / "ws")
    subs = {}
    for i, sid in enumerate(("sub-01_ses-a", "sub-02_ses-a", "sub-03_ses-a", "sub-04")):
        out = _fake_scan(w.root, sid, fa=0.45 + 0.01 * i)
        _add_maps_and_route(out, shift=(1.0 * i, 0, 0), offset=0.5 + 0.01 * i)
        subs[sid] = {"id": sid, "dwi": "x.nii.gz", "t1": "t1.nii.gz"}
    _fake_scan(w.root, "sub-05", fa=0.44)                  # no T1: tables only
    subs["sub-05"] = {"id": "sub-05", "dwi": "x.nii.gz"}
    w.update(lambda d: d["subjects"].update(subs))
    return w


def test_names():
    assert bids_prefix("01", "a", "sub-01_ses-a") == ("sub-01_ses-a", Path("sub-01") / "ses-a" / "dwi")
    assert bids_prefix("CON01", "", "x")[0] == "sub-CON01"
    assert column_name("bundle:tractseg:AF_left:FA") == "bundle_tractseg_AF_left_FA"
    assert column_name("3T scanner") == "m_3T_scanner"
    shape, aff = mni_grid(2)
    assert shape == (99, 117, 95) and aff[0, 0] == 2 and tuple(aff[:3, 3]) == (-98, -134, -72)
    assert mni_grid(1)[0] == (197, 233, 189)


def test_warp_reproduces_a_known_mapping(tmp_path):
    _fake_scan(tmp_path, "scan")
    out = tmp_path / "subjects" / "scan"
    d = np.array([1.5, -0.5, 0.8])
    A, T = _add_maps_and_route(out, shift=(2.0, -1.0, 0.5), scale=1.05, disp=d)
    assert t1_route(out) is not None and set(scan_maps(out)) == {"FA", "MD", "mask"}
    shape, aff = mni_grid(2)
    M = ScanToMNI(t1_route(out), shape, aff)
    fa, faff = nib.load(str(scan_maps(out)["FA"])).get_fdata(), nib.load(str(scan_maps(out)["FA"])).affine
    w = M.sample(fa, faff)
    ijk = np.indices(shape, dtype=float).reshape(3, -1).T
    mni = ijk @ aff[:3, :3].T + aff[:3, 3]
    dwi = ((mni + d) @ A[:3, :3].T + A[:3, 3]) @ T[:3, :3].T + T[:3, 3]   # template → T1 (warp) → DWI
    expect = (0.5 + dwi @ COEF).reshape(shape)
    ok = np.isfinite(w)
    assert ok.mean() > 0.85
    np.testing.assert_allclose(w[ok], expect[ok], atol=2e-5)


def test_export_study(ws, tmp_path):
    s = export_study(ws, sample="processed", log=lambda m: None)
    E = Path(s["folder"])
    assert s["scans"] == 5 and s["scans_with_maps"] == 4 and "sub-05" in s["skipped_maps"]
    fa = E / "sub-01" / "ses-a" / "dwi" / "sub-01_ses-a_space-MNI152NLin2009bAsym_res-2_param-FA_dwimap.nii.gz"
    img = nib.load(str(fa))
    assert img.shape == (99, 117, 95) and int(img.header["sform_code"]) == 4
    assert (E / "sub-04" / "dwi").is_dir()
    # group mean and SD equal those of the four exported maps, voxel by voxel
    maps = np.stack([nib.load(str(p)).get_fdata() for p in sorted(E.glob("sub-*/**/*param-FA_dwimap.nii.gz"))])
    masks = np.stack([nib.load(str(p)).get_fdata() for p in sorted(E.glob("sub-*/**/*desc-brain_mask.nii.gz"))]) > 0
    both = masks.all(0)
    mean = nib.load(str(E / "group" / "space-MNI152NLin2009bAsym_res-2_param-FA_desc-mean_dwimap.nii.gz")).get_fdata()
    sd = nib.load(str(E / "group" / "space-MNI152NLin2009bAsym_res-2_param-FA_desc-sd_dwimap.nii.gz")).get_fdata()
    np.testing.assert_allclose(mean[both], maps[:, both].mean(0), atol=1e-5)
    np.testing.assert_allclose(sd[both], maps[:, both].std(0, ddof=1), atol=1e-5)
    # tables
    with open(E / "tables" / "measures.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["scan"] for r in rows] == ["sub-01_ses-a", "sub-02_ses-a", "sub-03_ses-a", "sub-04", "sub-05"]
    assert float(rows[2]["FA_median_brain"]) == pytest.approx(0.47) and rows[0]["session"] == "a"
    with open(E / "tables" / "measures_dictionary.csv", newline="") as f:
        d = {r["column"]: r for r in csv.DictReader(f)}
    assert d["FA_median_brain"]["family"] == "whole-brain"
    with open(E / "tables" / "scans.csv", newline="") as f:
        sc = {r["scan"]: r for r in csv.DictReader(f)}
    assert sc["sub-05"]["maps_written"] == "" and "T1" in sc["sub-05"]["note"]
    assert sc["sub-01_ses-a"]["maps_written"] == "FA MD" and float(sc["sub-01_ses-a"]["fa_group_correlation"]) > 0.9
    assert (E / sc["sub-01_ses-a"]["alignment_figure"]).exists() and "fa_t1_wm_correlation" in sc["sub-01_ses-a"]
    assert (E / "README.txt").exists() and json.loads((E / "dataset_description.json").read_text())["DatasetType"] == "derivative"


def test_tables_only_and_map_choice(ws):
    s = export_study(ws, ws.root / "only_md", sample="processed", maps=["MD"], log=lambda m: None)
    E = Path(s["folder"])
    assert not list(E.glob("sub-*/**/*param-FA*")) and len(list(E.glob("sub-*/**/*param-MD*"))) == 4
    s = export_study(ws, ws.root / "tables_only", sample="processed", do_maps=False, log=lambda m: None)
    assert not list(Path(s["folder"]).glob("sub-*")) and s["tables"]["measures.csv"] == 5


def test_region_means(tmp_path):
    out = tmp_path / "subjects" / "scan"
    _fake_scan(tmp_path, "scan")
    _add_maps_and_route(out)
    t1d = out / "CONNECTOME" / "T1"
    laff = np.diag([1.0, 1.0, 1.0, 1.0])
    laff[:3, 3] = [-60, -60, -40]
    lab = np.zeros((120, 120, 80), np.int16)
    lab[10:40, 20:50, 10:30] = 1
    lab[70:90, 30:60, 40:70] = 2
    nib.save(nib.Nifti1Image(lab, laff), str(t1d / "T1w_atlas-toy_space-dwi.nii.gz"))
    (out / "CONNECTOME" / "toy").mkdir()
    (out / "CONNECTOME" / "toy" / "nodes.tsv").write_text("index\tname\themisphere\n1\tleft box\tL\n2\tright box\tR\n")
    rows = region_means(out, scan_maps(out))
    by = {(r[1], r[4]): r for r in rows}
    for li in (1, 2):
        w = np.argwhere(lab == li) @ laff[:3, :3].T + laff[:3, 3]
        expect = 0.5 + w @ COEF                                            # the map's formula at each atlas voxel
        r = by[(li, "FA")]
        assert r[2] == ("left box" if li == 1 else "right box") and r[7] == len(w)
        assert r[5] == pytest.approx(expect.mean(), abs=1e-5) and r[6] == pytest.approx(np.median(expect), abs=1e-5)
        assert r[8] == pytest.approx(len(w) / 1000) and r[9] == 1.0


def test_flag_low():
    from dmriplat.export import _flag_low
    recs = [{"scan": f"s{i}", "fa_t1_wm_correlation": v} for i, v in enumerate([0.63, 0.64, 0.62, 0.65, 0.63, 0.41])]
    _flag_low(recs, "fa_t1_wm_correlation", "fits less well", lambda m: None)
    assert [r["scan"] for r in recs if r.get("maps_note")] == ["s5"]


def test_scans_aligned_with_the_old_method_are_flagged(ws):
    for sid, q in (("sub-01_ses-a", {"nonlinear_correlation": 0.7}), ("sub-02_ses-a", {"nonlinear_correlation": 0.9, "method": "FastWarp SyN"})):
        (ws.root / "subjects" / sid / "CONNECTOME" / "T1" / "t1.json").write_text(json.dumps({"registration": {"pass2": q}}))
    s = export_study(ws, sample="processed", log=lambda m: None)
    assert "process this scan again" in s["alignment_flags"]["sub-01_ses-a"]
    assert "process this scan again" not in s["alignment_flags"].get("sub-02_ses-a", "")

"""A later run with fewer models keeps the earlier maps of the same series in the record."""
import json
import os

from dmriplat.micro_workflow import keep_earlier_models


def _run(tmp_path, series_newer):
    dwi = tmp_path / "a.nii.gz"
    dwi.write_text("x")
    for m in ("DTI_FA", "DKI_MK", "DKI_AK", "NODDI_NDI"):
        (tmp_path / f"a_{m}.nii.gz").write_text("x")
    t = dwi.stat().st_mtime + (100 if series_newer else -100)
    os.utime(dwi, (t, t))
    path = tmp_path / "a_micro.json"
    path.write_text(json.dumps({"maps": {"DTI_FA": 1, "DKI_MK": 2, "DKI_AK": 3, "NODDI_NDI": 4, "FW_F": 5},
                                "plan": {"run": {"dti": {}, "dki": {}, "noddi": {}, "fwdti": {}}}, "fwdti_no_tissue_voxels": 7}))
    rep, out = {"maps": {"DTI_FA": 9}, "plan": {"run": {"dti": {}}, "skipped": {}}}, {"DTI_FA": "new"}
    keep_earlier_models(rep, out, path, dwi)
    return rep, out


def test_earlier_models_are_kept(tmp_path):
    rep, out = _run(tmp_path, series_newer=False)
    assert rep["maps"] == {"DTI_FA": 9, "DKI_MK": 2, "DKI_AK": 3, "NODDI_NDI": 4}      # FW_F: file gone
    assert set(rep["plan"]["run"]) == {"dti", "dki", "noddi"} and set(out) == set(rep["maps"])


def test_maps_of_an_earlier_preprocessing_are_not(tmp_path):
    rep, out = _run(tmp_path, series_newer=True)
    assert rep["maps"] == {"DTI_FA": 9} and out == {"DTI_FA": "new"}

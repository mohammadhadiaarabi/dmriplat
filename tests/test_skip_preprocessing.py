"""Analysis on a scan's existing preprocessed series (Run tab: Skip preprocessing)."""
import pytest

from dmriplat.gui import server


def test_preprocessed_series_needs_gradients(tmp_path):
    d = tmp_path / "PREPROCESSED"
    d.mkdir()
    (d / "a_preproc.nii.gz").write_bytes(b"")
    assert server.preprocessed_series(tmp_path) is None
    for x in ("bval", "bvec"):
        (d / f"a_preproc.{x}").write_text("0")
    assert server.preprocessed_series(tmp_path) == tuple(str(d / f"a_preproc.{x}") for x in ("nii.gz", "bval", "bvec"))


def test_skip_preprocessing_runs_the_analysis_only(tmp_path):
    s = {"id": "sub-01", "dwi": "raw.nii.gz", "bval": "raw.bval", "bvec": "raw.bvec"}
    with pytest.raises(ValueError, match="no preprocessed series"):
        server.pipeline_args(s, {"skip_preproc": True, "csd": True}, tmp_path)
    d = tmp_path / "PREPROCESSED"
    d.mkdir()
    for x in ("nii.gz", "bval", "bvec"):
        (d / f"a_preproc.{x}").write_text("0")
    args = server.pipeline_args(s, {"skip_preproc": True, "csd": True}, tmp_path)
    assert str(d / "a_preproc.nii.gz") in args and "raw.nii.gz" not in args
    wf = (tmp_path / "workflow_request.toml").read_text(encoding="utf-8")
    assert "tensor" in wf and "eddy" not in wf and "denoise" not in wf

"""A possible reverse scan that cannot be used is mentioned, not dropped silently."""
import json

import nibabel as nib
import numpy as np
import pytest

from dmriplat.batch import discover


@pytest.mark.parametrize("direction,used", [("j", True), ("i-", False)])
def test_reverse_scan_with_a_wrong_direction_is_reported(tmp_path, direction, used):
    d = tmp_path / "sub-01" / "dwi"
    d.mkdir(parents=True)
    for acq, n, pe in (("AP", 20, "j-"), ("PA", 2, direction)):
        stem = d / f"sub-01_acq-{acq}_dwi"
        nib.save(nib.Nifti1Image(np.zeros((2, 2, 2, n), np.float32), np.eye(4)), f"{stem}.nii.gz")
        (d / f"{stem.name}.bval").write_text(" ".join(["0"] * n))
        (d / f"{stem.name}.bvec").write_text("\n".join([" ".join(["0"] * n)] * 3))
        (d / f"{stem.name}.json").write_text(json.dumps({"PhaseEncodingDirection": pe}))
    (s,) = discover(tmp_path)
    assert (s.reverse is not None) == used
    assert any("not used for distortion correction" in n for n in s.notes) != used

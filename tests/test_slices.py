"""Odd/even slice intensity: real stripes are removed, signal dropout is not taken for stripes."""
import json

import nibabel as nib
import numpy as np

from dmriplat.preproc import slices


def _series(tmp_path, stripe=0.0, dropout=()):
    rng = np.random.default_rng(1)
    nx, nz = 24, 40
    g = np.linspace(-1, 1, nx)
    head = (g[:, None] ** 2 + g[None] ** 2 < .8).astype(float)
    z = np.linspace(-1, 1, nz)
    bv = np.array([0.] * 3 + [1000.] * 17)
    data = np.empty((nx, nx, nz, len(bv)), np.float32)
    for v, b in enumerate(bv):
        s = (1000 if b == 0 else 400) * (1 - .3 * z ** 2 + .1 * z)
        s = s * np.where(np.arange(nz) % 2 == 1, 1 + stripe, 1)
        data[..., v] = head[..., None] * s + rng.normal(0, 5, (nx, nx, nz))
    clean = data.copy()
    for v in dropout:
        data[:, :, 11:29:2, v] *= .2
    nib.save(nib.Nifti1Image(data, np.eye(4)), tmp_path / "in.nii.gz")
    np.savetxt(tmp_path / "in.bval", bv[None], fmt="%d")
    return data, clean


def test_real_stripes_are_removed_also_with_dropout(tmp_path):
    data, _ = _series(tmp_path, stripe=-.06, dropout=(6, 9))
    rep = slices.run(tmp_path / "in.nii.gz", tmp_path / "out.nii.gz", tmp_path / "in.bval", log=lambda *_: None)
    assert rep["applied"]
    assert abs(rep["odd_minus_even_percent_by_shell"]["1000"] + 6) < .5
    assert rep["median_abs_percent_after"] < .5
    out = nib.load(tmp_path / "out.nii.gz").get_fdata()
    gain = out[12, 12, :, 6] / data[12, 12, :, 6]
    assert np.all(np.abs(gain - 1) < .05)
    json.dumps(rep)


def test_dropout_is_not_a_stripe(tmp_path):
    _series(tmp_path, dropout=(5, 8, 12))
    rep = slices.run(tmp_path / "in.nii.gz", tmp_path / "out.nii.gz", tmp_path / "in.bval", log=lambda *_: None)
    assert not rep["applied"]
    assert not (tmp_path / "out.nii.gz").exists()


def test_only_the_shell_with_stripes_is_corrected(tmp_path):
    data, _ = _series(tmp_path)
    data[:, :, 1::2, 3:] *= .94
    nib.save(nib.Nifti1Image(data, np.eye(4)), tmp_path / "in.nii.gz")
    rep = slices.run(tmp_path / "in.nii.gz", tmp_path / "out.nii.gz", tmp_path / "in.bval", log=lambda *_: None)
    assert rep["shells_corrected"] == [1000]
    out = nib.load(tmp_path / "out.nii.gz").get_fdata()
    assert np.allclose(out[..., :3], data[..., :3])

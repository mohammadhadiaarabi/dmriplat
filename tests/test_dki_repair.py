"""Repair of impossible (negative) kurtosis: only impossible voxels change, and they come back near the truth."""
import nibabel as nib
import numpy as np
import pytest

from dmriplat.micro_workflow import run_micro
from dmriplat.models import dki
from dmriplat.models.sh import fibonacci_hemisphere


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(1)
    g = np.vstack([np.tile([1.0, 0, 0], (6, 1)), fibonacci_hemisphere(30), fibonacci_hemisphere(50)])
    b = np.r_[np.zeros(6), np.full(30, 1000.0), np.full(50, 2500.0)]
    n = 60
    # two Gaussian compartments along x: positive kurtosis in every direction
    c2 = g[:, 0] ** 2
    s = 1000 * (0.5 * np.exp(-b * (0.15e-3 + 0.9e-3 * c2)) + 0.5 * np.exp(-b * (1.0e-3 + 1.3e-3 * c2)))
    clean = np.tile(s, (n, 1)) * (1 + 0.004 * rng.standard_normal((n, len(b))))
    low = clean.copy()
    low[30:, :6] *= 0.75                     # b0 signal too low, as after Gibbs ringing: kurtosis below 0
    return b, g, clean, low


def test_only_impossible_voxels_change_and_come_back(data):
    b, g, clean, low = data
    truth, fit = dki.fit_dki(clean, b, g).maps(), dki.fit_dki(low, b, g)
    assert not dki.implausible(dki.fit_dki(clean, b, g)).any()
    new, bad, done = dki.repair_b0(low, b, g, fit)
    assert bad[30:].all() and not bad[:30].any() and (done == bad).all()
    for k in ("dt", "w", "s0", "evals", "evecs"):
        np.testing.assert_array_equal(getattr(new, k)[:30], getattr(fit, k)[:30])
    before, after = fit.maps(), new.maps()
    for k in ("MK", "RK", "MKT"):
        e0, e1 = (np.abs(m[k][30:] - truth[k][30:]).mean() for m in (before, after))
        assert e1 < 0.5 * e0, (k, e0, e1)


def test_without_b0_volumes_nothing_is_repaired(data):
    b, g, _, low = data
    k = b > 0
    fit = dki.fit_dki(low[:, k], b[k], g[k])
    new, _, done = dki.repair_b0(low[:, k], b[k], g[k], fit)
    assert new is fit and not done.any()


@pytest.mark.parametrize("on", [True, False])
def test_record_mask_and_switch(tmp_path, data, on):
    b, g, _, low = data
    img = nib.Nifti1Image(low.reshape(5, 4, 3, -1).astype(np.float32), np.diag([-2, 2, 2, 1]))
    nib.save(img, tmp_path / "a.nii.gz")
    np.savetxt(tmp_path / "a.bval", b[None])
    np.savetxt(tmp_path / "a.bvec", g.T)
    r = run_micro(tmp_path / "a.nii.gz", tmp_path / "MICRO", mask=np.ones((5, 4, 3), bool), models=("dki",),
                  dki_repair=on, log=lambda m: None)
    rep = r["report"]["plan"]["run"]["dki"]["repair"]
    m = np.asarray(nib.load(r["outputs"]["DKI_repaired_mask"]).dataobj)
    assert rep["on"] is on and rep["implausible"] == 30 and rep["repaired"] == m.sum() == (30 if on else 0)
    from dmriplat.tractometry import find_maps
    assert not any("mask" in k for k in find_maps([tmp_path / "MICRO"]))      # not taken for a measure


def test_methods_file_is_written_after_a_workflow_run():
    import inspect
    from dmriplat.workflow import engine
    assert "write_methods(out)" in inspect.getsource(engine.run_workflow)


def test_export_notices_mixed_processing(tmp_path):
    import json
    from dmriplat.export import kurtosis_repair
    for name, run in (("new", {"dki": {"repair": {"on": True}}}), ("old", {"dki": {"max_b": 3000}}), ("none", {"dti": {}})):
        (tmp_path / name / "MICRO").mkdir(parents=True)
        (tmp_path / name / "MICRO" / "a_micro.json").write_text(json.dumps({"plan": {"run": run}}))
    assert [kurtosis_repair(tmp_path / n) for n in ("new", "old", "none")] == ["repaired", "not repaired", None]

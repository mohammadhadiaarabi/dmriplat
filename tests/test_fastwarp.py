"""Alignment to a template with FastWarp: a known warp is recovered, in dmriplat's conventions."""

import numpy as np
import pytest
from scipy import ndimage

from dmriplat import nonlinear as nl
from dmriplat.autotrack import subject_to_template
from dmriplat.t1seg import alignment_check, load_warp, save_warp


def _head(shape=(56, 64, 52), seed=0):
    """A smooth asymmetric "brain" with structure inside."""
    g = np.stack(np.indices(shape), -1) - np.array(shape) / 2
    r = np.sqrt((g[..., 0] / 21) ** 2 + (g[..., 1] / 26) ** 2 + (g[..., 2] / 19) ** 2)
    tex = ndimage.gaussian_filter(np.random.default_rng(seed).normal(size=shape), 2.5)
    img = (100 + 40 * tex / tex.std()) * (r < 1)
    img[(np.abs(g[..., 0] - 7) < 4) & (np.abs(g[..., 1] + 5) < 5) & (np.abs(g[..., 2]) < 4)] = 220
    return ndimage.gaussian_filter(np.maximum(img, 0), 0.7).astype(np.float32)


@pytest.fixture(scope="module")
def case():
    """fixed(x) = moving(T(x + u(x))): a left-handed 3 mm template grid, a rotated, scaled moving image."""
    fixed_aff = np.array([[-3.0, 0, 0, 84], [0, 3, 0, -96], [0, 0, 3, -78], [0, 0, 0, 1]])
    a = np.deg2rad(8)
    T = np.eye(4)
    T[:3, :3] = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]) * 0.93
    T[:3, 3] = [4, -6, 9]
    mov_aff = np.array([[0, 0, 3.0, -80], [-3, 0, 0, 100], [0, 3, 0, -80], [0, 0, 0, 1]])
    fixed = _head()

    def u(p):
        return 4 * np.stack([np.sin(p[:, 1] / 25), np.cos(p[:, 2] / 28), np.sin(p[:, 0] / 27)], 1)
    ms = (68, 58, 62)                                          # moving(y) = fixed(x), x + u(x) = T⁻¹y
    y = np.indices(ms).reshape(3, -1).T @ mov_aff[:3, :3].T + mov_aff[:3, 3]
    Ti = np.linalg.inv(T)
    z = y @ Ti[:3, :3].T + Ti[:3, 3]
    x = z.copy()
    for _ in range(20):
        x = z - u(x)
    v = (x - fixed_aff[:3, 3]) @ np.linalg.inv(fixed_aff[:3, :3]).T
    moving = ndimage.map_coordinates(fixed, v.T, order=1).reshape(ms).astype(np.float32)
    w, q = subject_to_template(moving, mov_aff, fixed, fixed_aff, spacing=3.0)
    p = np.argwhere(ndimage.binary_erosion(fixed > 20, iterations=3)) @ fixed_aff[:3, :3].T + fixed_aff[:3, 3]
    true = (p + u(p)) @ T[:3, :3].T + T[:3, 3]
    return fixed, fixed_aff, moving, mov_aff, w, q, p, true


def test_known_warp_is_recovered(case):
    *_, w, q, p, true = case
    err = np.linalg.norm(w.map_points(p) - true, axis=1)
    assert err.mean() < 1.5, err.mean()                        # half a voxel; the images are 3 mm
    assert np.linalg.norm(w.inverse_points(w.map_points(p)) - p, axis=1).mean() < 0.5
    assert q["method"] == "FastWarp SyN" and q["nonlinear_correlation"] > max(0.95, q["affine_correlation"])
    assert q["folded_share"] == 0 and nl.plausible(w.affine_T)


def test_saved_warp_and_old_warps(case, tmp_path):
    *_, w, q, p, true = case
    save_warp(w, tmp_path / "w.npz")
    r = load_warp(tmp_path / "w.npz")
    assert np.abs(r.map_points(p) - w.map_points(p)).max() < 0.5 and r.inv_disp is not None
    np.savez_compressed(tmp_path / "old.npz", affine_T=w.affine_T, disp=w.disp, grid_affine=w.grid_affine)   # ≤ 0.34
    o = load_warp(tmp_path / "old.npz")
    assert np.linalg.norm(o.inverse_points(o.map_points(p)) - p, axis=1).mean() < 0.1


def test_alignment_check_warns():
    w = nl.Warp(np.eye(4), np.zeros((3, 4, 4, 4)), np.eye(4), [])
    ok = alignment_check(w, {"affine_correlation": 0.7, "nonlinear_correlation": 0.9, "folded_share": 0.0}, None, np.eye(4))
    assert "warning" not in ok
    for q in ({"affine_correlation": 0.7, "nonlinear_correlation": 0.69}, {"affine_correlation": 0.2, "nonlinear_correlation": 0.3},
              {"affine_correlation": 0.7, "nonlinear_correlation": 0.9, "folded_share": 0.05}):
        assert "MNI" in alignment_check(w, q, None, np.eye(4))["warning"]


def test_a_failed_start_is_tried_again(case, monkeypatch):
    fixed, fa, moving, ma, w, *_ = case
    calls = []

    def fake(*a, init=None, **k):
        calls.append(init)
        bad = nl.Warp(np.diag([1.0, 1, 1, 1]) + np.array([[0, 0, 0, 90]] + [[0] * 4] * 3), w.disp * 0, w.grid_affine, [], w.disp * 0)
        return (bad if init is None else w), {"method": "FastWarp SyN"}
    monkeypatch.setattr(nl, "register_nonlinear", fake)
    monkeypatch.setattr("dmriplat.autotrack._own_affine", lambda *a: w.affine_T)
    r, q = subject_to_template(moving, ma, fixed, fa, spacing=3.0)
    assert len(calls) == 2 and r is w and q["start"] == "second attempt"


def test_sheared_header_and_engine_choice(monkeypatch):
    A = np.diag([2.0, 2, 2, 1])
    A[0, 1] = 0.2
    arr, vs, org, D = nl._itk(np.ones((10, 10, 10), np.float32), A)
    assert np.allclose(D @ D.T, np.eye(3)) and arr.max() > 0.9
    from dmriplat import accel
    monkeypatch.delenv("FASTWARP_ENGINE", raising=False)
    monkeypatch.setattr(accel, "_override", "cpu")
    assert nl._engine() == "cpu"
    monkeypatch.setattr(accel, "_override", None)
    monkeypatch.delenv("DMRIPLAT_DEVICE", raising=False)
    assert nl._engine() == "auto"


def test_memory_shortage_uses_a_coarser_grid(monkeypatch):
    import fastwarp
    seen = []

    def reg(f, m, prefix, iso_mm, outputs, engine, **k):
        seen.append(iso_mm)
        if iso_mm < 2:
            raise fastwarp.HostMemoryError("too small")
        return {}
    monkeypatch.setattr(fastwarp, "register_syn", reg)
    monkeypatch.setenv("FASTWARP_ENGINE", "cpu")
    assert nl._run(None, None, "x", 1.0, lambda m: None)["iso_mm"] == 2.0 and seen == [1.0, 1.5, 2.0]


def test_a_failing_graphics_card_falls_back_to_the_processor(monkeypatch):
    import fastwarp

    class Panic(BaseException):
        pass
    used = []

    def reg(f, m, prefix, iso_mm, outputs, engine, **k):
        used.append(engine)
        if engine != "cpu":
            raise Panic("driver")
        return {}
    monkeypatch.setattr(fastwarp, "register_syn", reg)
    monkeypatch.setattr(fastwarp, "gpu_available", lambda: True)
    monkeypatch.setenv("FASTWARP_ENGINE", "auto")
    log = []
    nl._run(None, None, "x", 1.0, log.append)
    assert used == ["auto", "cpu"] and any("graphics card" in m for m in log)


def test_old_alignments_are_recognised(tmp_path):
    import json
    from dmriplat.t1seg import aligned_with_old_method, atlases_in
    assert not aligned_with_old_method(tmp_path) and atlases_in(tmp_path) == ("dk-t1",)
    for q, old in (({"nonlinear_correlation": 0.7}, True), ({"nonlinear_correlation": 0.9, "method": "FastWarp SyN"}, False)):
        (tmp_path / "t1.json").write_text(json.dumps({"registration": {"pass1": q, "pass2": q}}))
        assert aligned_with_old_method(tmp_path) is old
    for n in ("T1w_atlas-schaefer-100-7.nii.gz", "T1w_atlas-schaefer-100-7_space-dwi.nii.gz", "T1w_atlas-dk-t1.nii.gz"):
        (tmp_path / n).touch()
    assert atlases_in(tmp_path) == ("dk-t1", "schaefer-100-7")
    from dmriplat.workflow import engine, modules  # noqa: F401
    assert set(engine.REVISIONS) <= set(engine.REGISTRY)      # results made before 0.35.0 are not reused

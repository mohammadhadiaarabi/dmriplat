"""Numerical reference tests: a noise-free phantom with known answers.

Two layers:
1. **Known answers** (physics): each model must recover the values the phantom was built with,
   within tolerances that reflect the method (e.g. GQI peaks lie on a direction grid).
2. **Reference snapshot** (consistency): every number is compared with
   tests/data/numerical_reference.json, so a change that alters results, even slightly and
   even when still "plausible", fails here and must be explained (and the snapshot updated with
   `python tests/test_numerical_reference.py --update`).

The phantom: b = 0 ×3, b = 1000 ×30 and b = 2500 ×45 directions; voxels with one fibre along x,
y or the diagonal (λ = 1.7, 0.3, 0.3 µm²/ms), free water (3 µm²/ms), tissue with 30 % free water,
a NODDI voxel (NDI 0.6, ODI 0.2, FISO 0.1) and two fibres crossing at 90°.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from dmriplat.models import csd, dki, dti, fwdti, gqi, noddi, sh
from dmriplat.models.response import _iso_response, wm_response_from_voxels

REF = Path(__file__).parent / "data" / "numerical_reference.json"
WM = (1.7e-3, 0.3e-3, 0.3e-3)


def scheme():
    d1 = sh.fibonacci_hemisphere(30)
    rot = np.array([[np.cos(.3), -np.sin(.3), 0], [np.sin(.3), np.cos(.3), 0], [0, 0, 1]])
    d2 = sh.fibonacci_hemisphere(45) @ rot.T
    bvecs = np.vstack([[1, 0, 0], [1, 0, 0], d1, d2, [1, 0, 0]])
    bvals = np.r_[0, 0, np.full(30, 1000.), np.full(45, 2500.), 0]
    return bvals, bvecs


def tensor_signal(bvals, bvecs, evals, axis):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    d = evals[1] + (evals[0] - evals[1]) * (bvecs @ a) ** 2
    return np.exp(-bvals * d)


def voxels(b, g):
    fx, fy = tensor_signal(b, g, WM, [1, 0, 0]), tensor_signal(b, g, WM, [0, 1, 0])
    csf = np.exp(-b * 3e-3)
    return {"fibre_x": fx, "fibre_y": fy, "fibre_d": tensor_signal(b, g, WM, [1, 1, 1]), "csf": csf,
            "fw30": 0.7 * tensor_signal(b, g, (1.5e-3, 0.4e-3, 0.4e-3), [0, 0, 1]) + 0.3 * csf,
            "cross": 0.5 * fx + 0.5 * fy,
            "noddi": noddi.simulate(b, g, np.array([1., 0, 0]), 0.6, 0.2, 0.1)}


def _angles(peaks, axes):
    p = peaks[~np.isnan(peaks).any(1)]
    return [float(np.degrees(np.arccos(np.clip(np.abs(p @ (np.asarray(a) / np.linalg.norm(a))).max(), 0, 1))))
            for a in axes]


def compute() -> dict:
    b, g = scheme()
    V = voxels(b, g)
    names = list(V)
    S = 1000.0 * np.stack([V[k] for k in names])
    data, out = S[:, None, None, :], {}
    mask = np.ones(data.shape[:3], bool)
    t = dti.fit_tensor(data, b, g, mask)
    out["dti"] = {n: {"FA": float(t.fa[i, 0, 0]), "MD": float(t.md[i, 0, 0])} for i, n in enumerate(names)}
    sel = b <= 3000
    km = dki.fit_dki(S[:, sel], b[sel], g[sel]).maps()
    out["dki"] = {n: {m: float(km[m][i]) for m in ("MK", "AK", "RK", "MKT", "KFA")} for i, n in enumerate(names)}
    s0 = S[:, b < 50].mean(1)
    f = fwdti.fit_fw_multishell(S, b, g, s0)
    out["fwdti"] = {n: {"f": float(f.f[i]), "FA": float(f.fa[i]), "MD": float(f.md[i])} for i, n in enumerate(names)}
    mu = np.array([t.evecs[i, 0, 0][:, 0] for i in range(len(names))])
    nd = noddi.fit_noddi(S, b, g, s0, mu)
    out["noddi"] = {n: {"NDI": float(nd.ndi[i]), "ODI": float(nd.odi[i]), "FISO": float(nd.fiso[i])}
                    for i, n in enumerate(names)}
    # orientations: responses from the single-fibre and free-water voxels
    wm = wm_response_from_voxels(1000 * np.stack([V["fibre_x"], V["fibre_y"], V["fibre_d"]]),
                                 np.array([[1, 0, 0], [0, 1, 0], np.ones(3) / np.sqrt(3)]), b, g, lmax=8)
    resp = {"wm": wm, "csf": _iso_response(1000 * V["csf"][None], b)}
    S2 = 1000 * np.stack([V["cross"], V["fibre_x"], V["csf"]])
    d2 = S2[:, None, None, :]
    m2 = np.ones(d2.shape[:3], bool)
    fit = csd.fit_csd(d2, b, g, m2, resp, lmax=8, workers=1)
    pk, amp = csd.find_peaks(fit.wm_fod().reshape(len(S2), -1), 8, n_peaks=3)
    out["csd"] = {"cross_angles_deg": _angles(pk[0], [[1, 0, 0], [0, 1, 0]]),
                  "cross_n_peaks": int((~np.isnan(amp[0])).sum()),
                  "single_angle_deg": _angles(pk[1], [[1, 0, 0]])[0],
                  "wm_fraction": [float(x) for x in fit.tissue("wm").reshape(-1)],
                  "csf_fraction": [float(x) for x in fit.tissue("csf").reshape(-1)]}
    gq = gqi.fit_gqi(d2, b, g, m2, n_peaks=3, rel_threshold=0.3)
    pg = gq.peaks.reshape(len(S2), -1, 3)
    out["gqi"] = {"cross_angles_deg": _angles(pg[0], [[1, 0, 0], [0, 1, 0]]),
                  "single_angle_deg": _angles(pg[1], [[1, 0, 0]])[0],
                  "gfa": [float(x) for x in gq.gfa.reshape(-1)]}
    return out


@pytest.fixture(scope="module")
def res():
    return compute()


def _fa(ev):
    ev = np.asarray(ev, float)
    md = ev.mean()
    return float(np.sqrt(1.5) * np.sqrt(((ev - md) ** 2).sum()) / np.sqrt((ev ** 2).sum()))


def test_dti_known_answers(res):
    d = res["dti"]
    for v in ("fibre_x", "fibre_y", "fibre_d"):
        assert d[v]["FA"] == pytest.approx(_fa(WM), abs=1e-4)          # 0.7990
        assert d[v]["MD"] == pytest.approx(np.mean(WM), rel=1e-4)      # 0.767 µm²/ms
    assert d["csf"]["FA"] < 1e-3 and d["csf"]["MD"] == pytest.approx(3e-3, rel=1e-4)


def test_dki_known_answers(res):
    k = res["dki"]
    for v in ("fibre_x", "fibre_y", "fibre_d", "csf"):      # Gaussian diffusion: no kurtosis
        assert all(abs(k[v][m]) < 1e-6 for m in ("MK", "AK", "RK", "MKT", "KFA")), (v, k[v])
    for v in ("fw30", "cross", "noddi"):                     # mixtures: kurtosis > 0
        assert k[v]["MK"] > 0.2


def test_free_water_known_answers(res):
    f = res["fwdti"]
    assert f["fw30"]["f"] == pytest.approx(0.3, abs=0.005)
    assert f["fw30"]["FA"] == pytest.approx(_fa((1.5e-3, 0.4e-3, 0.4e-3)), abs=0.005)   # tissue FA 0.686
    assert f["csf"]["f"] == pytest.approx(1.0, abs=0.005)
    for v in ("fibre_x", "fibre_y", "fibre_d"):
        assert f[v]["f"] < 0.005 and f[v]["FA"] == pytest.approx(_fa(WM), abs=1e-3)


def test_noddi_known_answers(res):
    n = res["noddi"]["noddi"]
    assert n["NDI"] == pytest.approx(0.6, abs=0.02)
    assert n["ODI"] == pytest.approx(0.2, abs=0.02)
    assert n["FISO"] == pytest.approx(0.1, abs=0.02)
    assert res["noddi"]["csf"]["FISO"] == pytest.approx(1.0, abs=0.02)


def test_crossing_fibres(res):
    c, q = res["csd"], res["gqi"]
    assert c["cross_n_peaks"] == 2 and max(c["cross_angles_deg"]) < 2.0 and c["single_angle_deg"] < 1.0
    assert c["wm_fraction"][1] == pytest.approx(1.0, abs=0.05) and c["csf_fraction"][2] == pytest.approx(1.0, abs=0.01)
    assert max(q["cross_angles_deg"]) < 6.0 and q["single_angle_deg"] < 6.0   # grid peaks, then refined


def _compare(a, b, path=""):
    if isinstance(a, dict):
        assert set(a) == set(b), f"{path}: keys {sorted(set(a) ^ set(b))}"
        for k in a:
            _compare(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, list):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _compare(x, y, f"{path}[{i}]")
    else:
        # tight enough to catch a real change; loose enough for BLAS/CPU differences between systems
        assert a == pytest.approx(b, rel=1e-4, abs=1e-6), f"{path}: {a} differs from the reference {b}"


def test_matches_reference_snapshot(res):
    assert REF.exists(), "no reference yet: python tests/test_numerical_reference.py --update"
    _compare(res, json.loads(REF.read_text(encoding="utf-8")))


if __name__ == "__main__" and "--update" in sys.argv:
    REF.parent.mkdir(exist_ok=True)
    REF.write_text(json.dumps(compute(), indent=1) + "\n", encoding="utf-8")
    print("written", REF)

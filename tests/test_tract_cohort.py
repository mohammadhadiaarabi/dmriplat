"""Tract profiles across a study (dmriplat.tract_cohort)."""

import json

import numpy as np
import pytest
from scipy import stats

from dmriplat.gui.server import Workspace
from dmriplat.tract_cohort import (asymmetry, band, direction, figure, lr_flip, options, partner, profiles,
                                   read_profiles_ok, summary_csv)

from test_cohort import _fake_scan

N = 100
X = np.arange(N)
# a left arcuate-like course running posterior → anterior; the right one is its mirror image
CORE_L = np.stack([-40 + 0 * X, -60 + 1.0 * X, 10 + 10 * np.sin(X / 30)], 1)


def _write(out, values: dict, ok_bad=(), core_r_reversed=False, old_format=False):
    d = out / "TRACTOMETRY" / "tractseg_csd"
    d.mkdir(parents=True)
    head = "bundle\tnode\tmetric\tvalue\tstreamlines" + ("" if old_format else "\tok")
    lines = [head]
    for (b, m), v in values.items():
        for j in range(N):
            bad = j in ok_bad
            s = 5 if bad else 200
            lines.append(f"{b}\t{j}\t{m}\t{v[j]:.6g}\t{s}" + ("" if old_format else f"\t{0 if bad else 1}"))
    (d / "profiles.tsv").write_text("\n".join(lines) + "\n")
    core_r = CORE_L * np.array([-1, 1, 1])
    (d / "cores.json").write_text(json.dumps({"to_mni": np.eye(4).tolist(), "cores_world_mm": {
        "AF_left": CORE_L.tolist(), "AF_right": (core_r[::-1] if core_r_reversed else core_r).tolist(),
        "CST_left": np.stack([-20 + 0 * X, -20 + 0 * X, -40 + X], 1).tolist()}}))


@pytest.fixture
def ws(tmp_path):
    w = Workspace(tmp_path / "ws")
    rng = np.random.default_rng(1)
    subs, meta = {}, {}
    for i in range(8):
        sid = f"sub-{i + 1:02d}"
        out = _fake_scan(w.root, sid)
        pat = i % 2 == 1
        left = 0.5 + 0.1 * np.sin(X / 15) - (0.05 if pat else 0) + rng.normal(0, 0.01, N)
        right = left - 0.02
        _write(out, {("AF_left", "FA"): left, ("AF_right", "FA"): right[::-1] if i == 0 else right,
                     ("CST_left", "FA"): left + 0.1}, ok_bad=(0, 1, 99), core_r_reversed=False)
        subs[sid] = {"id": sid, "dwi": "x.nii.gz", "t1": "t1.nii.gz"}
        meta[sid] = {"group": "patient" if pat else "control", "age": str(40 + 3 * i)}
    w.update(lambda d: (d["subjects"].update(subs), d.update({"metadata": {"values": meta, "report": {"columns": ["group", "age"]}}})))
    return w


def test_band_matches_t_interval():
    rng = np.random.default_rng(3)
    V = rng.normal(1, 0.2, (9, 5))
    V[2, 1] = np.nan
    b = band(V)
    for j in range(5):
        x = V[:, j][np.isfinite(V[:, j])]
        lo, hi = stats.t.interval(0.95, len(x) - 1, loc=x.mean(), scale=stats.sem(x))
        assert b["n"][j] == len(x)
        assert b["mean"][j] == pytest.approx(x.mean()) and b["sd"][j] == pytest.approx(x.std(ddof=1))
        assert b["lo"][j] == pytest.approx(lo) and b["hi"][j] == pytest.approx(hi)


def test_geometry_helpers():
    assert partner("AF_left") == "AF_right" and partner("CPH_R") == "CPH_L" and partner("CC_4") is None
    assert direction(CORE_L) == {"axis": 1, "start": "posterior", "end": "anterior"}
    assert direction(np.stack([-40 + X, 0 * X, 0 * X], 1))["start"] == "left"
    mirror = CORE_L * np.array([-1, 1, 1])
    assert not lr_flip(CORE_L, mirror) and lr_flip(CORE_L, mirror[::-1])
    assert asymmetry(np.array([0.6]), np.array([0.4]))[0] == pytest.approx(0.4)


def test_read_profiles(tmp_path):
    out = tmp_path / "a"
    out.mkdir()
    _write(out, {("AF_left", "FA"): np.full(N, 0.5)}, ok_bad=(3,))
    v, ok = read_profiles_ok(out / "TRACTOMETRY" / "tractseg_csd" / "profiles.tsv")[("AF_left", "FA")]
    assert len(v) == N and not ok[3] and ok.sum() == N - 1
    out2 = tmp_path / "b"
    out2.mkdir()
    _write(out2, {("AF_left", "FA"): np.full(N, 0.5)}, ok_bad=(3,), old_format=True)   # 0.15.0 files: no ok column
    _, ok2 = read_profiles_ok(out2 / "TRACTOMETRY" / "tractseg_csd" / "profiles.tsv")[("AF_left", "FA")]
    assert not ok2[3] and ok2.sum() == N - 1


def test_profiles_groups_and_views(ws):
    o = options(ws, "processed")
    assert o["sources"]["tractseg_csd"]["bundles"] == ["AF_left", "AF_right", "CST_left"]
    assert o["columns"]["group"]["levels"] == ["control", "patient"]
    r = profiles(ws, "tractseg_csd", "AF_left", "FA", "processed", by="group")
    p = r["panels"][0]
    g = {x["name"]: x for x in p["groups"]}
    assert set(g) == {"control", "patient"} and g["control"]["n_scans"] == 4
    assert g["control"]["mean"][0] is None and g["control"]["n"][0] == 0          # unreliable node left out
    ctrl = np.array([c["values"] for c in p["curves"] if c["group"] == "control"], float)
    assert g["control"]["mean"][50] == pytest.approx(ctrl[:, 50].mean(), abs=1e-6)
    assert g["control"]["mean"][50] - g["patient"]["mean"][50] == pytest.approx(0.05, abs=0.02)
    assert r["geometry"]["direction"]["start"] == "posterior" and "CST_left" in r["geometry"]["context"]
    r_all = profiles(ws, "tractseg_csd", "AF_left", "FA", "processed", by="group", reliable_only=False)
    assert r_all["panels"][0]["groups"][0]["n"][0] == 4
    lr = profiles(ws, "tractseg_csd", "AF_left", "FA", "processed", by="group", view="lr")
    assert [p["bundle"] for p in lr["panels"]] == ["AF_left", "AF_right"] and not lr["geometry"]["partner_reversed"]
    asym = profiles(ws, "tractseg_csd", "AF_left", "FA", "processed", view="asym")
    c = {x["scan"]: x for x in asym["panels"][0]["curves"]}
    assert c["sub-03"]["values"][50] == pytest.approx(0.02 / ((2 * 0.5 + 0.1 * 2 * np.sin(50 / 15) - 0.02) / 2), rel=0.05)
    num = profiles(ws, "tractseg_csd", "AF_left", "FA", "processed", by="age")
    assert num["numeric_by"] and [x["name"] for x in num["panels"][0]["groups"]] == ["all scans"]
    with pytest.raises(ValueError):
        profiles(ws, "tractseg_csd", "CST_left", "FA", "processed", view="lr")       # no partner
    with pytest.raises(ValueError):
        profiles(ws, "tractseg_csd", "AF_left", "FA", "processed", by="height")       # no such column


def test_reversed_partner_is_matched(tmp_path):
    w = Workspace(tmp_path / "ws")
    subs = {}
    for i in range(3):
        sid = f"sub-{i}"
        out = _fake_scan(w.root, sid)
        _write(out, {("AF_left", "FA"): X / 100, ("AF_right", "FA"): X[::-1] / 100}, core_r_reversed=True)
        subs[sid] = {"id": sid, "dwi": "x.nii.gz"}
    w.update(lambda d: d["subjects"].update(subs))
    r = profiles(w, "tractseg_csd", "AF_left", "FA", "processed", view="asym", reliable_only=False)
    assert r["geometry"]["partner_reversed"]
    assert np.allclose([v for v in r["panels"][0]["curves"][0]["values"][1:]], 0, atol=1e-6)   # reversed back: no asymmetry


def test_csv_and_figure(ws, tmp_path):
    r = profiles(ws, "tractseg_csd", "AF_left", "FA", "processed", by="group", view="lr")
    lines = summary_csv(r).splitlines()
    assert lines[0].startswith("panel,group,node,mean") and len(lines) == 1 + 2 * 2 * N
    for f in ("fig.png", "fig.svg"):
        assert figure(r, tmp_path / f).stat().st_size > 1000


def test_scan_running_the_other_way_is_turned_round(tmp_path):
    """An oblique bundle can get opposite directions in different scans: node k must still be the same place."""
    w = Workspace(tmp_path / "ws")
    subs = {}
    for i in range(4):
        sid = f"sub-{i}"
        out = _fake_scan(w.root, sid)
        v = X / 100.0
        _write(out, {("AF_left", "FA"): v[::-1] if i == 2 else v, ("AF_right", "FA"): v})
        if i == 2:                                     # this scan's core (and profile) run backwards
            f = out / "TRACTOMETRY" / "tractseg_csd" / "cores.json"
            d = json.loads(f.read_text())
            d["cores_world_mm"]["AF_left"] = d["cores_world_mm"]["AF_left"][::-1]
            f.write_text(json.dumps(d))
        subs[sid] = {"id": sid, "dwi": "x.nii.gz"}
    w.update(lambda d: d["subjects"].update(subs))
    r = profiles(w, "tractseg_csd", "AF_left", "FA", "processed", reliable_only=False)
    assert r["geometry"]["scans_reversed"]["AF_left"] == 1
    curves = np.array([c["values"] for c in r["panels"][0]["curves"]], float)
    assert np.allclose(curves, X / 100.0, atol=1e-6)
    assert r["panels"][0]["groups"][0]["sd"][50] == pytest.approx(0, abs=1e-6)


def test_no_confidence_band_from_two_scans():
    b = band(np.array([[0.4, 0.5], [0.5, 0.52]]))
    assert np.allclose(b["mean"], [0.45, 0.51]) and np.isnan(b["lo"]).all() and np.isnan(b["hi"]).all()
    assert np.isfinite(band(np.array([[0.4], [0.5], [0.45]]))["lo"]).all()

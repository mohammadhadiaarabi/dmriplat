"""Cerebellum module: atlas file reading, tract classification, network check, parcel fitting."""

import numpy as np

from dmriplat import cerebellum as cb


def test_bundlesdata_and_coordinates(tmp_path):
    rng = np.random.default_rng(0)
    pts = rng.uniform(0, 180, (5, 21, 3)).astype("<f4")
    with open(tmp_path / "x.bundlesdata", "wb") as f:
        for c in pts:
            np.array([21], "<i4").tofile(f)
            c.tofile(f)
    assert np.allclose(cb.read_bundlesdata(tmp_path / "x.bundlesdata"), pts)
    assert np.allclose(cb.aims_to_mni(np.array([90.0, 111.0, 120.0])), [0, -20, -11])


def _line(a, b, n=21):
    return np.linspace(a, b, n).astype(np.float32)


def test_classify_with_atlas_distance():
    A = np.stack([_line([0, 0, 0], [60, 0, 0]) + [0, dy, 0] for dy in (-1, 0, 1)])
    B = np.stack([_line([0, 40, 0], [0, 100, 0]) + [dx, 0, 0] for dx in (-1, 0, 1)])
    sub = np.stack([_line([0, 2, 0], [60, 2, 0]), _line([60, 0, 1], [0, 0, 1]), _line([5, 40, 0], [5, 100, 0]),
                    _line([0, 0, 50], [60, 0, 50]), _line([0, 0, 0], [180, 0, 0])])
    lab, d = cb.classify(sub, {"A": (A, 4.0), "B": (B, 8.0)})
    assert lab.tolist() == [0, 0, 1, -1, -1]
    assert abs(d[0] - 1.0) < 1e-4 and abs(d[1] - 1.0) < 1e-4


def test_network_check_counts_same_network_streamlines():
    nodes = [{"name": f"7Networks_{h}_{n}_1", "structure": "cortex"} for h in ("LH", "RH") for n in cb._YEO7_SCHAEFER]
    n_cx = len(nodes)
    nodes += [{"name": f"{n}_{h}", "atlas": "buckner7", "network": n, "hemisphere": h, "structure": "cerebellum"}
              for h in ("L", "R") for n in cb.YEO7]
    C = np.ones((len(nodes), len(nodes)))
    for i in range(7):
        C[n_cx + i, 7 + i] = C[7 + i, n_cx + i] = 20
    res = cb.network_check(C, nodes, n_cx)
    assert res["contralateral"]["same_network_share"] > 0.3 and res["contralateral"]["ratio_to_chance"] > 2
    assert abs(res["ipsilateral"]["same_network_share"] - 1 / 7) < 1e-3


def test_fill_keeps_good_labels_and_fills_from_nearest():
    lab = np.zeros((10, 3, 3), np.int32)
    lab[:4] = 1
    lab[6:] = 2
    out = cb._fill(lab, np.ones(lab.shape, bool), lab > 0, (1, 1, 1))
    assert (out[:5] == 1).all() and (out[5:] == 2).all()


def test_cerebellar_autotrack_settings():
    p = cb.CEREBELLAR_AUTOTRACK(0)
    assert p.share["DRTC_L"] == {"CTC_L"} and p.share["CTC_R"] == {"DRTC_R"}
    assert p.otsu_range[1] < 0.5 and p.min_batches > 10


def test_corticopontine_reassignment_by_cortical_end():
    from types import SimpleNamespace as NS
    from dmriplat import t1_parcellation as tp
    seg = np.zeros((40, 10, 10), np.int16)
    seg[0:3] = tp.IDX["ctx-lh-superiorfrontal"]          # left frontal at x = 0–2
    seg[37:40] = tp.IDX["ctx-rh-superiorparietal"]       # right parietal at x = 37–39
    aff = np.eye(4)
    to_front = np.stack([np.linspace(20, 1, 20), np.full(20, 5.0), np.full(20, 5.0)], 1)
    to_par = np.stack([np.linspace(20, 38, 20), np.full(20, 5.0), np.full(20, 5.0)], 1)
    nowhere = np.stack([np.linspace(15, 25, 20), np.full(20, 5.0), np.full(20, 5.0)], 1)
    res = [NS(name="PPC_R", streamlines=[to_front, to_front, to_par, nowhere], tolerance=30, stats={}),
           NS(name="PPC_L", streamlines=[], tolerance=30, stats={}),
           NS(name="FPC_L", streamlines=[], tolerance=30, stats={}),
           NS(name="SCP", streamlines=[nowhere], tolerance=22, stats={"streamlines": 1})]
    out, summ = cb.reassign_by_cortex(res, seg, aff, seg.shape, aff)
    got = {r.name: len(r.streamlines) for r in out}
    assert got["FPC_L"] == 2 and got["PPC_R"] == 1 and got["PPC_L"] == 0 and got["SCP"] == 1
    assert summ["dropped"] == 1 and summ["pooled"] == 4
    assert [r.name for r in out] == ["PPC_R", "PPC_L", "FPC_L", "SCP"]

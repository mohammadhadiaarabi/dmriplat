import numpy as np
from dmriplat.advisor import advise, describe_shells, _sh_order


def _dirs(n, seed=0):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - i / n)
    th = np.pi * (1 + 5 ** 0.5) * i
    return np.column_stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)])


def _table(shells, b0=5):
    b = [0.0] * b0
    g = [np.zeros(3)] * b0
    for bv, n in shells:
        b += [float(bv)] * n
        g += list(_dirs(n))
    return np.array(b), np.array(g)


def _levels(a):
    return {it["topic"]: it["level"] for it in a["items"]}


def test_sh_order():
    assert [_sh_order(n) for n in (5, 6, 15, 27, 28, 45, 64)] == [0, 2, 4, 4, 6, 8, 8]


def test_single_shell_hardi():
    b, g = _table([(1000, 64)])
    a = advise(b, g, voxel_mm=[2, 2, 2], has_t1=True)
    lv = _levels(a)
    assert a["scheme"] == "single-shell"
    assert lv["NODDI"] == "not possible" and lv["DKI"] == "not possible"
    assert lv["Free-water DTI"] == "caution"
    r = a["recommended"]
    assert r["csd"] and r["micro_dti"] and not r["micro_noddi"] and not r["micro_dki"]
    assert r["connectome"] and r["cerebellum"]
    assert any("second shell" in x for x in a["next_acquisition"])


def test_multi_shell():
    b, g = _table([(1000, 30), (2000, 60)])
    a = advise(b, g, voxel_mm=[1.5, 1.5, 1.5], has_reverse=True, has_t1=True)
    lv = _levels(a)
    assert a["scheme"] == "multi-shell"
    assert lv["NODDI"] == "recommended" and lv["DKI"] == "recommended"
    assert a["recommended"]["micro_noddi"] and a["recommended"]["micro_dki"]
    assert not a["next_acquisition"]


def test_dti_protocol_without_t1():
    b, g = _table([(1000, 12)], b0=1)
    a = advise(b, g, voxel_mm=[2.5, 2.5, 4])
    lv = _levels(a)
    assert a["scheme"] == "dti"
    assert not a["recommended"]["csd"] and not a["recommended"]["connectome"]
    assert lv["Cerebellum"] == "not possible" and lv["Distortion correction"] == "caution"
    assert lv["Resolution"] == "caution"


def test_cartesian_scheme_uses_gqi():
    rng = np.random.default_rng(1)
    b = np.r_[0, rng.choice(np.arange(200, 4100, 300), 200)].astype(float)
    g = np.r_[np.zeros((1, 3)), _dirs(200)]
    a = advise(b, g)
    assert a["scheme"] == "cartesian" and a["recommended"]["gqi"] and not a["recommended"]["micro_noddi"]


def test_clustered_directions_flagged():
    d = _dirs(30)
    d = d[d[:, 2] > 0.6]                      # only directions near z
    b = np.r_[0, np.full(len(d), 1000.0)]
    g = np.r_[np.zeros((1, 3)), d]
    a = advise(b, g)
    assert any(it["topic"] == "Direction coverage" for it in a["items"])
    assert describe_shells(b, g)["shells"][0]["largest_gap_deg"] > 35

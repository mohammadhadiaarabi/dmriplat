"""Markov (absorbing-chain) tractography: exact solves agree with sampled walks, bundles."""

import numpy as np

from dmriplat import markov as mk
from dmriplat.models import sh as shm


def _fod_along(dirs_field, lmax=8, sharp=10.0):
    g = shm.fibonacci_hemisphere(300)
    g = np.vstack([g, -g])
    B = shm.sh_basis(g, lmax)
    pinv = np.linalg.pinv(B)
    out = np.zeros(dirs_field.shape[:3] + (shm.n_coefs(lmax),), np.float32)
    for idx in np.ndindex(dirs_field.shape[:3]):
        vs = [v for v in dirs_field[idx] if np.linalg.norm(v) > 0]
        if vs:
            out[idx] = pinv @ sum(np.exp(sharp * ((g @ v) ** 2 - 1)) for v in vs)
    return out


def _cross_phantom():
    shape = (13, 7, 3)
    d = np.zeros(shape + (2, 3))
    roles = np.full(shape, mk.CSF, np.int8)
    roles[1:12, 3, 1] = mk.WM
    roles[6, 1:6, 1] = mk.WM
    d[1:12, 3, 1, 0] = (1, 0, 0)
    d[6, 1:6, 1, 1] = (0, 1, 0)
    roles[0, 3, 1] = roles[12, 3, 1] = mk.GM
    roles[6, 0, 1] = roles[6, 6, 1] = mk.GM
    return _fod_along(d), roles, np.diag([2.0, 2.0, 2.0, 1.0])


def test_rows_are_probabilities():
    fod, roles, aff = _cross_phantom()
    ch = mk.build_chain(fod, aff, roles)
    rs = np.asarray(ch.Q.sum(1)).ravel() + np.asarray(ch.R.sum(1)).ravel()
    assert np.all(rs <= 1 + 1e-9)
    eps = ch.info["stop_per_step"]
    assert 0 < eps < 0.01
    live = rs > 0
    assert np.allclose(rs[live], 1 - eps, atol=1e-6)
    assert ch.info["states"] == 26 * int((roles == mk.WM).sum())


def test_exact_solve_matches_sampled_walks():
    fod, roles, aff = _cross_phantom()
    ch = mk.build_chain(fod, aff, roles, prune=0)
    p = ch.launch()
    exact = mk.forward(ch, p)
    ends = ch.R.T @ exact
    mc_v, mc_e = mk.simulate(ch, p, 20000, seed=1)
    big = ends > 0.05 * ends.sum()
    assert np.allclose(mc_e[big], ends[big], rtol=0.06)
    ve, vm = ch.to_volume(exact), ch.to_volume(mc_v)
    assert abs(vm.sum() / ve.sum() - 1) < 0.03
    assert np.corrcoef(ve.ravel(), vm.ravel())[0, 1] > 0.99


def test_direction_memory_crosses_the_crossing():
    fod, roles, aff = _cross_phantom()
    ch = mk.build_chain(fod, aff, roles)
    xend = np.zeros(roles.shape, bool)
    xend[12, 3, 1] = True
    yend = np.zeros(roles.shape, bool)
    yend[6, 0, 1] = yend[6, 6, 1] = True
    h = mk.backward(ch, np.stack([ch.R @ ch.absorber_mask(xend), ch.R @ ch.absorber_mask(yend)], 1))
    v = int(np.flatnonzero(ch.wm_index == np.ravel_multi_index((5, 3, 1), roles.shape))[0])
    b = int(np.flatnonzero((mk.OFFSETS == (1, 0, 0)).all(1))[0])
    s = b * ch.n + v
    assert h[s, 0] > 0.8 and h[s, 1] < 0.15


def test_bundle_density_and_profile():
    fod, roles, aff = _cross_phantom()
    shape = roles.shape
    start = np.zeros(shape, bool)
    start[0:2, 3, 1] = True
    end = np.zeros(shape, bool)
    end[11:13, 3, 1] = True
    corridor = np.zeros(shape, bool)
    corridor[:, 2:5, :] = True
    seeds = (roles == mk.WM) & corridor & ~start & ~end
    fa = np.zeros(shape, np.float32)
    fa[...] = np.linspace(0.2, 0.8, shape[0])[:, None, None]
    bd = mk.BundleDef("X", corridor, start, end, seeds, np.array([[0.0, 6, 2], [24.0, 6, 2]]))
    r = mk.solve_bundle(fod, aff, roles, bd, maps={"FA": (fa, aff)}, n_nodes=20)
    assert r["expected_streamlines"] > 0.25 * seeds.sum()
    d = r["density"]
    assert d[2:11, 3, 1].min() > 0
    assert d[6, 1, 1] < 0.05 * d[6, 3, 1]
    assert abs(r["end_balance"] - 1) < 1e-6
    prof = r["profiles"]["FA"]
    ok = np.isfinite(prof)
    assert np.corrcoef(np.flatnonzero(ok), prof[ok])[0, 1] > 0.95
    assert 10 < r["mean_length_mm"] < 30


def test_connectome_counts_streamlines_once():
    fod, roles, aff = _cross_phantom()
    ch = mk.build_chain(fod, aff, roles)
    lab = np.zeros(roles.shape, int)
    lab[0, 3, 1], lab[12, 3, 1], lab[6, 0, 1], lab[6, 6, 1] = 1, 2, 3, 4
    al = mk.labels_on_absorbers(ch, lab, aff, max_mm=0.1)
    C, info = mk.connectome(ch, al, 4, np.ones(ch.n, bool), block=3)
    assert np.allclose(C, C.T)
    assert np.trace(C) + np.triu(C, 1).sum() <= ch.n + 1e-6
    assert C[0, 1] > 3 * C[0, 2] and C[2, 3] > 3 * C[0, 2]


def test_closed_loop_still_solves():
    """White matter walled in by CSF (a ring around a ventricle): walkers never reach an
    absorber; the per-step stopping probability keeps the solve finite."""
    shape = (9, 9, 3)
    roles = np.full(shape, mk.CSF, np.int8)
    d = np.zeros(shape + (2, 3))
    for i in range(1, 8):
        for j in range(1, 8):
            if i in (1, 7) or j in (1, 7):
                roles[i, j, 1] = mk.WM
                d[i, j, 1, 0] = (1, 0, 0) if j in (1, 7) else (0, 1, 0)
    ch = mk.build_chain(_fod_along(d), np.diag([2.0, 2.0, 2.0, 1.0]), roles)
    v = mk.forward(ch, ch.launch())
    assert np.all(np.isfinite(v)) and v.sum() < 1e5


def test_flags_for_weak_markov_bundles():
    from dmriplat.markov_workflow import _counterpart, flag_markov
    assert _counterpart("Association_ArcuateFasciculusL") == "Association_ArcuateFasciculusR"
    assert _counterpart("CST_left") == "CST_right" and _counterpart("CC_7") is None
    s = {"FornixL": {"expected_streamlines": 0.5, "dice_with_reference": 0.12, "low_weight_nodes": 65},
         "FornixR": {"expected_streamlines": 30.0, "dice_with_reference": 0.4, "low_weight_nodes": 10},
         "AF_left": {"expected_streamlines": 300.0, "dice_with_reference": 0.6, "low_weight_nodes": 3}}
    f = flag_markov(s)
    assert len(f["FornixL"]) == 4 and "FornixR" not in f and "AF_left" not in f

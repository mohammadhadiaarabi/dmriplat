"""The subject's own T1 parcellation (BrainChop) and functional atlases placed on it."""

import numpy as np

from dmriplat import t1_parcellation as tp


def test_label_tables():
    nd = tp.nodes()
    assert len(nd) == 84 and nd[0]["name"] == "ctx-lh-bankssts" and nd[-1]["name"] == "Right-Cerebellum-Cortex"
    assert sum(n["structure"] == "cortex" for n in nd) == 68
    assert sum(n["structure"] == "subcortex" for n in nd) == 14
    assert tp.dk_labels(np.array([0, 1, 34, 35, 68, 69, 85, 97, 98, 103])).tolist() == [0, 1, 34, 35, 68, 69, 0, 83, 84, 0]


def test_check_flags_swapped_hemispheres():
    seg = np.zeros((20, 10, 10), np.int16)
    seg[2:8, 2:8, 2:8] = tp.IDX["Right-Cerebral-White-Matter"]
    seg[12:18, 2:8, 2:8] = tp.IDX["Left-Cerebral-White-Matter"]
    w = tp.check(seg, np.diag([10.0, 10.0, 10.0, 1.0]))
    assert any("left hemisphere lies to the right" in x for x in w)


def test_guided_moves_parcels_into_compatible_regions():
    seg = np.zeros((20, 6, 6), np.int16)
    seg[:10], seg[10:] = 1, 2
    warped = np.zeros(seg.shape, np.int32)
    warped[:13], warped[13:18] = 1, 2
    N = np.zeros((3, len(tp.MINDSNAP_LABELS)))
    N[1, 1], N[2, 2] = 1000, 1000
    out, st = tp.guided(warped, seg, N, (1, 1, 1), [1, 2])
    assert (out[:10] == 1).all() and (out[10:] == 2).all()
    assert st["reassigned"] == 3 * 36 and st["filled"] == 2 * 36 and st["kept"] == 15 * 36


def test_small_parcels_survive():
    seg = np.full((10, 10, 10), 97, np.int16)
    warped = np.ones(seg.shape, np.int32)
    warped[0, 0, :2] = 2
    N = np.zeros((3, len(tp.MINDSNAP_LABELS)))
    N[1, 97], N[2, 97] = 100000, 50
    out, _ = tp.guided(warped, seg, N, (1, 1, 1), [97])
    assert (out == 2).sum() == 2

import json
import os

import numpy as np

from dmriplat import connectome_groups as G


def _blocks(sizes, seed=0):
    rng = np.random.default_rng(seed)
    lab = np.repeat(np.arange(len(sizes)), sizes)
    W = rng.random((len(lab), len(lab))) * 0.05 + (lab[:, None] == lab[None, :]) * (1 + rng.random((len(lab), len(lab))))
    W = (W + W.T) / 2
    np.fill_diagonal(W, 0)
    return W, lab


def test_planted_groups_are_found_and_stable():
    W, lab = _blocks([12, 8, 5])
    p = np.random.default_rng(1).permutation(len(lab))
    c = G.communities(W[np.ix_(p, p)], starts=20)
    assert G.adjusted_rand(c["labels"], lab[p]) == 1.0
    assert c["groups"] == 3 and c["stability"].min() > 0.99
    assert list(np.bincount(c["labels"])[1:]) == [12, 8, 5]          # numbered by size


def test_region_without_connections_is_no_group():
    W, _ = _blocks([6, 6])
    W[3] = W[:, 3] = 0
    c = G.communities(W, starts=5)
    assert c["labels"][3] == 0 and c["groups"] == 2 and c["stability"][3] == 0


def test_adjusted_rand():
    assert G.adjusted_rand([1, 1, 2, 2], [5, 5, 3, 3]) == 1.0
    rng = np.random.default_rng(0)
    r = [G.adjusted_rand(rng.integers(0, 4, 200), rng.integers(0, 4, 200)) for _ in range(50)]
    assert abs(np.mean(r)) < 0.02


def test_strongest_edges_and_within_share():
    W, lab = _blocks([10, 10])
    e = G.strongest_edges(W)
    w = [x[2] for x in e]
    assert len(e) == 19 and w == sorted(w) and np.isclose(w[-1], W.max(), atol=1e-6)
    assert all(lab[i] == lab[j] for i, j, _ in e)
    assert G.within_share(W, lab) > 0.9 and G.within_share(W, np.zeros(20)) == 1.0


def test_groups_data_files_and_cache(tmp_path):
    W, lab = _blocks([9, 7])
    np.savetxt(tmp_path / "connectome_sift2.txt", W)
    net = ["Vis", "Default"]
    (tmp_path / "nodes.tsv").write_text("index\tname\tstructure\themisphere\tnetwork\tdwi_coverage\n" + "".join(
        f"{i + 1}\tr{i}\tcortex\t{'LR'[g]}\t{net[i % 2]}\t1.0\n" for i, g in enumerate(lab)), encoding="utf-8")
    r = G.groups_data(tmp_path)
    assert r["agreement_with_hemispheres"] == 1.0 and r["agreement_with_networks"] < 0.2 and r["has_networks"]
    assert len((tmp_path / "communities.tsv").read_text(encoding="utf-8").splitlines()) == 17
    assert G.groups_data(tmp_path) == json.loads(json.dumps(r))
    np.savetxt(tmp_path / "connectome_sift2.txt", W[::-1, ::-1])     # a new connectome is not answered from the old file
    t = (tmp_path / "communities.json").stat().st_mtime + 5
    os.utime(tmp_path / "connectome_sift2.txt", (t, t))
    assert G.groups_data(tmp_path)["edges"] != r["edges"]

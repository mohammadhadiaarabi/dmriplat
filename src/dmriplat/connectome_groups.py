"""Groups of regions in a structural connectome, for the diagram "Wiring vs functional networks".

Two ways to group the same regions:

* wiring: communities of this person's SIFT2 connectome (Louvain, Blondel et al. 2008). One start of
  the method can stop at different groups, so it is started 100 times; the partition with the highest
  modularity is kept, and `stability` says how well each region's group is found again;
* function: the network label that the atlas gives each cortical region (Schaefer 2018, networks of
  Yeo 2011, from the resting-state fMRI of other people). Nothing functional is measured here.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .connectome import louvain, modularity_q

STARTS = 100
MAX_EDGES = 3000


def adjusted_rand(a, b) -> float:
    """Adjusted Rand index (Hubert & Arabie 1985): 1 = same grouping, about 0 = chance."""
    a = np.unique(np.asarray(a), return_inverse=True)[1]
    b = np.unique(np.asarray(b), return_inverse=True)[1]
    if len(a) < 2:
        return 1.0
    t = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(t, (a, b), 1)

    def pairs(x):
        return float((x * (x - 1) / 2).sum())
    e = pairs(t.sum(0)) * pairs(t.sum(1)) / (len(a) * (len(a) - 1) / 2)
    m = (pairs(t.sum(0)) + pairs(t.sum(1))) / 2
    return 1.0 if m == e else (pairs(t) - e) / (m - e)


def communities(W, starts: int = STARTS) -> dict:
    """Best of `starts` Louvain runs. Labels 1..n by size; 0 = region without connections."""
    W = np.array(W, float)
    np.fill_diagonal(W, 0)
    W = (W + W.T) / 2
    n = len(W)
    lab = np.zeros(n, int)
    stab = np.zeros(n)
    on = np.flatnonzero(W.sum(1) > 0)
    if not len(on):
        return {"labels": lab, "stability": stab, "modularity_Q": 0.0, "groups": 0, "range": [0, 0], "agreement": 1.0}
    A = W[np.ix_(on, on)]
    runs = [louvain(A, seed=s) for s in range(starts)]
    best = runs[int(np.argmax([q for _, q in runs]))][0]
    same = best[:, None] == best[None, :]
    s = np.zeros(len(on))
    for c, _ in runs:                       # overlap of a region's group with its group in each start
        o = c[:, None] == c[None, :]
        s += (o & same).sum(1) / (o | same).sum(1)
    u, size = np.unique(best, return_counts=True)
    rank = {g: i + 1 for i, g in enumerate(u[np.argsort(-size, kind="stable")])}
    lab[on] = [rank[g] for g in best]
    stab[on] = s / starts
    k = [len(np.unique(c)) for c, _ in runs]
    return {"labels": lab, "stability": stab, "modularity_Q": modularity_q(A, best), "groups": len(u),
            "range": [min(k), max(k)], "agreement": float(np.median([adjusted_rand(best, c) for c, _ in runs]))}


def within_share(W, labels) -> float:
    """Share of the total connection strength that stays inside groups."""
    W = np.array(W, float)
    np.fill_diagonal(W, 0)
    lab = np.asarray(labels)
    t = W.sum()
    return float((W * (lab[:, None] == lab[None, :])).sum() / t) if t > 0 else 0.0


def strongest_edges(W, limit: int = MAX_EDGES) -> list:
    """The strongest tenth of all possible pairs (at most `limit`), as [i, j, weight], weakest first."""
    W = np.asarray(W, float)
    i, j = np.triu_indices(len(W), 1)
    w = W[i, j]
    k = min(limit, len(w) // 10, int((w > 0).sum()))
    top = np.argsort(w, kind="stable")[len(w) - k:]
    return [[int(i[t]), int(j[t]), round(float(w[t]), 6)] for t in top]


def groups_data(folder: Path) -> dict:
    """Everything the diagram needs, for one CONNECTOME/<atlas> folder; kept in communities.json/.tsv."""
    folder = Path(folder)
    src, cache = folder / "connectome_sift2.txt", folder / "communities.json"
    if cache.exists() and cache.stat().st_mtime >= src.stat().st_mtime:
        try:
            r = json.loads(cache.read_text(encoding="utf-8"))
            if r.get("version") == 1:
                return r
        except ValueError:
            pass
    W = np.atleast_2d(np.loadtxt(src))
    rows = [ln.split("\t") for ln in (folder / "nodes.tsv").read_text(encoding="utf-8").splitlines()]
    nodes = [dict(zip(rows[0], x)) for x in rows[1:]]
    c = communities(W)
    lab = c.pop("labels")
    stab = c.pop("stability")
    net = np.array([x.get("network") or "" for x in nodes])
    hemi = np.array([x.get("hemisphere") or "" for x in nodes])
    cortex = np.array([x.get("structure") == "cortex" for x in nodes])
    has_net = len(set(net[cortex]) - {"", "cortex"}) > 1
    use = cortex & (lab > 0)
    r = {"version": 1, "starts": STARTS, **c,
         "nodes": [{"name": x["name"], "hemisphere": h, "structure": x.get("structure", ""), "group": int(g),
                    "stability": round(float(s), 3), "network": n if has_net else ""}
                   for x, h, g, s, n in zip(nodes, hemi, lab, stab, net)],
         "edges": strongest_edges(W), "pairs_connected": int((np.triu(W, 1) > 0).sum()),
         "within": within_share(W, lab), "has_networks": has_net,
         "within_networks": within_share(W, net) if has_net else None,
         # both on the same cortical regions, so that the two numbers can be compared
         "agreement_with_networks": adjusted_rand(lab[use], net[use]) if has_net and use.any() else None,
         "agreement_with_hemispheres": adjusted_rand(lab[use], hemi[use]) if use.any() else None}
    try:
        cache.write_text(json.dumps(r), encoding="utf-8")
        (folder / "communities.tsv").write_text(
            "name\themisphere\tstructure\tcommunity\tstability\tnetwork\n" + "".join(
                f"{x['name']}\t{x['hemisphere']}\t{x['structure']}\t{x['group']}\t{x['stability']}\t{x['network']}\n"
                for x in r["nodes"]), encoding="utf-8")
    except OSError:                         # a read-only study folder: show the diagram all the same
        pass
    return r

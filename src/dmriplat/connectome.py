"""Structural connectome matrices and graph analysis.

Matrices (as micapipe builds them with MRtrix tck2connectome): each streamline is assigned
to the parcels at its two ends — the endpoint's voxel, or the nearest labelled voxel within
``radius_mm`` (radial search; MRtrix's default mechanism) — and contributes
  * its SIFT2 weight to the **weighted connectome** (micapipe's main output),
  * 1 to the **streamline count**,
  * its length to the **edge length** matrix (weighted mean per edge),
  * the mean of a scalar map along it (FA, MD, …) to a **map-weighted** matrix (weighted mean).

Graph measures follow the definitions of the Brain Connectivity Toolbox (Rubinov & Sporns,
NeuroImage 52:1059, 2010), reimplemented: strength, degree, weighted clustering (Onnela
et al. 2005), characteristic path length and global efficiency on lengths 1/w, weighted
betweenness (Brandes 2001), modularity by the Louvain method (Blondel et al. 2008) and the
participation coefficient. Tests compare them with networkx.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.sparse.csgraph import shortest_path


@dataclass
class Connectome:
    weighted: np.ndarray     # SIFT2-weighted (or count if no weights)
    count: np.ndarray
    length: np.ndarray       # mean edge length (mm)
    maps: dict               # name → mean of map along streamlines per edge
    nodes: list
    assigned_fraction: float


def endpoint_labels(streamlines, labels: np.ndarray, affine: np.ndarray, radius_mm: float = 4.0) -> np.ndarray:
    """(n, 2) node indices (0 = unassigned) of each streamline's ends."""
    vs = np.sqrt((affine[:3, :3] ** 2).sum(0))
    dist, nearest = ndimage.distance_transform_edt(labels == 0, sampling=vs, return_indices=True)
    inv = np.linalg.inv(affine)
    ends = np.array([[s[0], s[-1]] for s in streamlines]).reshape(-1, 3)
    v = np.rint(ends @ inv[:3, :3].T + inv[:3, 3]).astype(int)
    v = np.clip(v, 0, np.array(labels.shape) - 1)
    d = dist[tuple(v.T)]
    nv = nearest[(slice(None),) + tuple(v.T)]
    lab = labels[tuple(nv)]
    lab[d > radius_mm] = 0
    return lab.reshape(-1, 2)


def streamline_map_means(streamlines, img: np.ndarray, affine: np.ndarray) -> np.ndarray:
    inv = np.linalg.inv(affine)
    out = np.empty(len(streamlines))
    for i, s in enumerate(streamlines):
        v = np.clip(np.rint(np.asarray(s) @ inv[:3, :3].T + inv[:3, 3]).astype(int), 0, np.array(img.shape) - 1)
        out[i] = float(np.mean(img[tuple(v.T)]))
    return out


def build(streamlines, labels, affine, nodes, weights=None, maps=None, radius_mm: float = 4.0) -> Connectome:
    n = len(nodes)
    ends = endpoint_labels(streamlines, labels, affine, radius_mm)
    ok = (ends > 0).all(1)
    a, b = ends[ok, 0] - 1, ends[ok, 1] - 1
    w = np.ones(len(streamlines)) if weights is None else np.asarray(weights, float)
    lengths = np.array([np.linalg.norm(np.diff(s, axis=0), axis=1).sum() for s in streamlines])

    def acc(vals):
        m = np.zeros((n, n))
        np.add.at(m, (a, b), vals)
        np.add.at(m, (b, a), vals)
        m[np.diag_indices(n)] /= 2  # self-connections were added twice
        return m
    W = acc(w[ok])
    C = acc(np.ones(ok.sum()))
    Lsum = acc(w[ok] * lengths[ok])
    L = np.divide(Lsum, W, out=np.zeros_like(W), where=W > 0)
    M = {}
    for k, (img, aff) in (maps or {}).items():
        vals = streamline_map_means(streamlines, img, aff)
        M[k] = np.divide(acc(w[ok] * vals[ok]), W, out=np.zeros_like(W), where=W > 0)
    return Connectome(W, C, L, M, nodes, float(ok.mean()) if len(ok) else 0.0)


# ----------------------------------------------------------------------------- graph measures
def _clean(W):
    W = np.array(W, float)
    np.fill_diagonal(W, 0)
    return np.maximum(W, W.T)


def strength(W):
    return _clean(W).sum(1)


def degree(W):
    return (_clean(W) > 0).sum(1)


def clustering_onnela(W):
    W = _clean(W)
    Wn = (W / W.max()) ** (1 / 3) if W.max() > 0 else W
    k = (W > 0).sum(1)
    cyc = np.diag(Wn @ Wn @ Wn)
    den = k * (k - 1)
    return np.divide(cyc, den, out=np.zeros(len(W)), where=den > 0)


def distances(W):
    W = _clean(W)
    L = np.divide(1.0, W, out=np.zeros_like(W), where=W > 0)
    return shortest_path(L, directed=False)


def charpath_efficiency(W):
    D = distances(W)
    n = len(D)
    off = ~np.eye(n, dtype=bool)
    fin = np.isfinite(D) & off
    lam = float(D[fin].mean()) if fin.any() else np.inf
    eff = float(np.where(fin, 1.0 / np.where(fin, D, 1), 0)[off].mean())
    return lam, eff


def betweenness_wei(W):
    """Brandes' algorithm on lengths 1/w; normalised like BCT ((n−1)(n−2))."""
    W = _clean(W)
    n = len(W)
    L = np.divide(1.0, W, out=np.zeros_like(W), where=W > 0)
    nbrs = [np.flatnonzero(W[i] > 0) for i in range(n)]
    bc = np.zeros(n)
    for s in range(n):
        S, P = [], [[] for _ in range(n)]
        sigma = np.zeros(n)
        sigma[s] = 1
        dist = np.full(n, np.inf)
        dist[s] = 0
        pq = [(0.0, s)]
        done = np.zeros(n, bool)
        while pq:
            d, v = heapq.heappop(pq)
            if done[v]:
                continue
            done[v] = True
            S.append(v)
            for u in nbrs[v]:
                nd = d + L[v, u]
                if nd < dist[u] - 1e-12:
                    dist[u] = nd
                    heapq.heappush(pq, (nd, u))
                    sigma[u] = sigma[v]
                    P[u] = [v]
                elif abs(nd - dist[u]) <= 1e-12:
                    sigma[u] += sigma[v]
                    P[u].append(v)
        delta = np.zeros(n)
        while S:
            w = S.pop()
            for v in P[w]:
                delta[v] += sigma[v] / sigma[w] * (1 + delta[w])
            if w != s:
                bc[w] += delta[w]
    bc /= 2  # undirected
    return bc / ((n - 1) * (n - 2) / 2) if n > 2 else bc


def modularity_q(W, ci):
    W = _clean(W)
    m2 = W.sum()
    k = W.sum(1)
    same = ci[:, None] == ci[None, :]
    return float(((W - np.outer(k, k) / m2) * same).sum() / m2) if m2 > 0 else 0.0


def louvain(W, seed: int = 0, gamma: float = 1.0):
    """Louvain community detection (Blondel et al. 2008); returns (labels, Q)."""
    rng = np.random.default_rng(seed)
    A = _clean(W)
    n0 = len(A)
    membership = np.arange(n0)
    while True:
        n = len(A)
        m2 = A.sum()
        if m2 == 0:
            break
        k = A.sum(1)
        com = np.arange(n)
        tot = k.copy()
        improved = True
        moved_any = False
        while improved:
            improved = False
            for i in rng.permutation(n):
                ci = com[i]
                ki = k[i]
                w_to = np.bincount(com, weights=A[i], minlength=n)
                w_to[ci] -= A[i, i]
                tot[ci] -= ki
                gains = w_to - gamma * tot * ki / m2
                best = int(np.argmax(gains))
                if gains[best] <= gains[ci] + 1e-12:
                    best = ci
                com[i] = best
                tot[best] += ki
                if best != ci:
                    improved = moved_any = True
        uniq, com = np.unique(com, return_inverse=True)
        membership = com[membership]
        if not moved_any or len(uniq) == n:
            break
        agg = np.zeros((len(uniq), len(uniq)))
        np.add.at(agg, (com[:, None].repeat(n, 1), com[None, :].repeat(n, 0)), A)
        A = agg
    return membership + 1, modularity_q(W, membership)


def participation(W, ci):
    W = _clean(W)
    k = W.sum(1)
    kc = np.stack([W[:, ci == c].sum(1) for c in np.unique(ci)], 1)
    return np.where(k > 0, 1 - ((kc / np.maximum(k, 1e-12)[:, None]) ** 2).sum(1), 0)


def graph_measures(W) -> dict:
    """Weighted and binary graph measures.

    Weighted path length, efficiency and betweenness use lengths 1/w on weights normalised by the
    largest weight (w / max w, the Brain Connectivity Toolbox convention), so global efficiency
    lies in [0, 1] and does not change with streamline count or tractogram size; on raw SIFT2
    sums it came out as 36 (Schaefer-100) and 9 (Schaefer-400). Clustering is Onnela's, which
    normalises by the largest weight itself. Node strength stays in the matrix's own units."""
    W = _clean(W)
    wmax = float(W.max()) if W.size else 0.0
    Wn = W / wmax if wmax > 0 else W
    lam, eff = charpath_efficiency(Wn)
    B = (W > 0).astype(float)
    lam_b, eff_b = charpath_efficiency(B)
    ci, q = louvain(W)
    n = len(W)
    return {"nodes": n, "density": float((W > 0).sum() / (n * (n - 1))),
            "characteristic_path_length": lam, "global_efficiency": eff,
            "mean_clustering": float(clustering_onnela(W).mean()), "modularity_Q": q,
            "n_modules": int(ci.max()),
            "binary": {"characteristic_path_length": lam_b, "global_efficiency": eff_b,
                       "mean_clustering": float(clustering_onnela(B).mean())},
            "units": {"weights": "as the matrix (SIFT2: sum of streamline weights, arbitrary units)",
                      "weighted_measures": "on w / max(w); path lengths are sums of 1 / (w / max w), "
                                           "so the shortest possible edge has length 1",
                      "max_weight": wmax},
            "nodal": {
                "strength": strength(W), "degree": degree(W), "clustering": clustering_onnela(W),
                "betweenness": betweenness_wei(W), "module": ci, "participation": participation(W, ci)}}

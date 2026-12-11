"""Generalized q-sampling imaging (GQI) and quantitative anisotropy (QA).

Written from the papers (no DSI Studio code used; DSI Studio is CC BY-NC-SA):
  Yeh FC, Wedeen VJ, Tseng WYI. "Generalized q-sampling imaging." IEEE Trans Med Imaging
  29:1626-1635 (2010).
  Yeh FC, Verstynen TD, Wang Y, Fernández-Miranda JC, Tseng WYI. "Deterministic diffusion
  fiber tracking improved by quantitative anisotropy." PLoS One 8:e80713 (2013).

The spin distribution function (an ODF) is a linear transform of the signal:

    ψ(û) = Σᵢ Sᵢ · sinc(σ √(6 D bᵢ) ⟨ĝᵢ, û⟩),   sinc(x) = sin(x)/x

σ: diffusion sampling length ratio (default 1.25, as recommended for in-vivo data);
6D = 0.01506 mm²/s (free-water diffusivity D ≈ 2.51×10⁻³, the constant used in published
GQI implementations). It works for any sampling scheme — single shell, multi-shell, DSI.

From ψ:
  ISO = min ψ (isotropic background), QA of fibre k = Z₀ (ψ(peak k) − ISO), with Z₀ scaling
  free-water diffusion to 1 (here 1 / the 99.5th percentile of ISO in the brain, i.e. CSF,
  rather than the single maximum, to be robust to one bright voxel). GFA = std(ψ)/rms(ψ).
Peaks are local maxima on an 8-fold tessellated icosahedron (642 directions), as in Yeh's
work; directions are in the scanner/world RAS+ frame.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SIX_D = 0.01506
DEFAULT_LENGTH_RATIO = 1.25


# ----------------------------------------------------------------------------- sphere
def icosphere(subdivisions: int = 8) -> tuple[np.ndarray, list]:
    """Icosahedron with each edge split into ``subdivisions`` parts, projected to the sphere.
    Returns vertices (10 n² + 2, 3) and neighbour lists."""
    t = (1 + 5 ** 0.5) / 2
    v = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t],
                  [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2),
         (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5),
         (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    n = subdivisions
    verts, key_to_idx, tris = [], {}, []

    def vid(p):
        p = p / np.linalg.norm(p)
        k = tuple(np.round(p, 9))
        if k not in key_to_idx:
            key_to_idx[k] = len(verts)
            verts.append(p)
        return key_to_idx[k]

    for a, b, c in f:
        grid = {}
        for i in range(n + 1):
            for j in range(n + 1 - i):
                k = n - i - j
                grid[i, j] = vid((i * v[a] + j * v[b] + k * v[c]) / n)
        for i in range(n):
            for j in range(n - i):
                tris.append((grid[i, j], grid[i + 1, j], grid[i, j + 1]))
                if i + j < n - 1:
                    tris.append((grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1]))
    verts = np.array(verts)
    nb = [set() for _ in verts]
    for a, b, c in tris:
        nb[a] |= {b, c}
        nb[b] |= {a, c}
        nb[c] |= {a, b}
    return verts, [np.array(sorted(s)) for s in nb]


def odf_sphere():
    """642 directions, neighbour index array (padded with self), and a hemisphere selector."""
    verts, nb = icosphere(8)
    k = max(len(x) for x in nb)
    pad = np.array([np.r_[x, np.full(k - len(x), i)] for i, x in enumerate(nb)])
    tilt = np.array([1e-3, 2e-3, 1.0])
    half = verts @ tilt > 0
    return verts, pad, half


# ----------------------------------------------------------------------------- model
def gqi_matrix(bvals, bvecs, dirs, length_ratio: float = DEFAULT_LENGTH_RATIO) -> np.ndarray:
    """A (n_dirs, n_volumes): ψ = A @ signal."""
    b = np.asarray(bvals, float)
    g = np.asarray(bvecs, float)
    norm = np.linalg.norm(g, axis=1, keepdims=True)
    g = np.where(norm > 1e-6, g / np.maximum(norm, 1e-12), 0.0)
    x = length_ratio * np.sqrt(SIX_D * b)[None, :] * (dirs @ g.T)
    return np.sinc(x / np.pi)  # numpy sinc is sin(πx)/(πx)


@dataclass
class GQIFit:
    peaks: np.ndarray   # (..., K, 3) unit vectors, world frame, NaN where absent
    qa: np.ndarray      # (..., K) Z₀-scaled QA, 0 where absent
    iso: np.ndarray     # (...) Z₀-scaled isotropic component
    gfa: np.ndarray
    z0: float
    mask: np.ndarray

    @property
    def nqa(self) -> np.ndarray:
        """QA normalised to the brain's high end (99.5th percentile of the first QA)."""
        ref = np.percentile(self.qa[..., 0][self.mask], 99.5)
        return self.qa / max(ref, 1e-12)


def fit_gqi(data: np.ndarray, bvals, bvecs, mask: np.ndarray, length_ratio: float = DEFAULT_LENGTH_RATIO,
            n_peaks: int = 5, rel_threshold: float = 0.0, chunk: int = 20000, return_odf: bool = False,
            refine: bool = True):
    """GQI per voxel. ``refine``: move each grid peak to the exact local maximum of ψ (the
    ODF has a closed form); DSI Studio keeps the 642-direction grid peaks (refine=False)."""
    from .csd import refine_peaks
    dirs, nb, half = odf_sphere()
    a = gqi_matrix(bvals, bvecs, dirs, length_ratio)
    lam = np.sqrt(SIX_D * np.asarray(bvals, float))
    gn = np.asarray(bvecs, float)
    gn = np.where(np.linalg.norm(gn, axis=1, keepdims=True) > 1e-6,
                  gn / np.maximum(np.linalg.norm(gn, axis=1, keepdims=True), 1e-12), 0.0)
    m = mask.astype(bool)
    y = data[m].astype(np.float64)
    n = len(y)
    peaks = np.full((n, n_peaks, 3), np.nan)
    qa_raw = np.zeros((n, n_peaks))
    iso_raw = np.zeros(n)
    gfa = np.zeros(n)
    odf_out = np.zeros((n, half.sum()), np.float32) if return_odf else None
    for s in range(0, n, chunk):
        psi = y[s:s + chunk] @ a.T  # (c, 642)
        iso = psi.min(1)
        iso_raw[s:s + chunk] = iso
        rms = np.sqrt(np.mean(psi ** 2, 1))
        gfa[s:s + chunk] = np.where(rms > 0, psi.std(1) / np.maximum(rms, 1e-12), 0)
        is_max = (psi >= psi[:, nb].max(-1)) & half[None] & (psi > iso[:, None])
        val = np.where(is_max, psi - iso[:, None], -np.inf)
        top = np.argsort(-val, axis=1)[:, :n_peaks]
        tv = np.take_along_axis(val, top, 1)
        ok = np.isfinite(tv) & (tv > rel_threshold * tv[:, :1])
        pk = dirs[top]
        tv = np.where(ok, tv + iso[:, None], tv)  # back to ψ values
        if refine:
            r, c = np.nonzero(ok)
            if len(r):
                yc = y[s:s + chunk]
                amp = lambda rows, d: np.einsum("nv,nv->n", rows, np.sinc(  # noqa: E731
                    length_ratio * lam[None] * (d @ gn.T) / np.pi))
                v2, a2 = refine_peaks(yc[r], pk[r, c], 0, steps=4, amp_fn=amp)
                better = a2 >= tv[r, c]
                pk[r[better], c[better]] = v2[better]
                tv[r[better], c[better]] = a2[better]
        tv = tv - iso[:, None]
        pk[~ok] = np.nan
        peaks[s:s + chunk] = pk
        qa_raw[s:s + chunk] = np.where(ok, tv, 0)
        if return_odf:
            odf_out[s:s + chunk] = psi[:, half]
    z0 = 1.0 / max(np.percentile(iso_raw, 99.5), 1e-12)
    shape = mask.shape

    def full(arr, fill=0.0):
        out = np.full(shape + arr.shape[1:], fill, np.float32)
        out[m] = arr
        return out
    fit = GQIFit(peaks=full(peaks, np.nan), qa=full(qa_raw * z0), iso=full(iso_raw * z0),
                 gfa=full(gfa), z0=float(z0), mask=m)
    return (fit, odf_out, dirs[half]) if return_odf else fit

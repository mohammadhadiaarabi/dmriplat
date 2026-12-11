"""Free-water elimination DTI.

Two-compartment model (Pasternak et al., MRM 2009):

    S = S0 [ (1 − f) exp(−b gᵀDg) + f exp(−b d_iso) ],   d_iso = 3.0e-3 mm²/s (free water, 37 °C)

* Multi-shell data (≥ 2 non-zero b-values): fitted voxel by voxel, which is well posed
  (Hoy et al., NeuroImage 2014). For every f on a grid the tissue signal
  (S − f S0 e^{−b d_iso}) / (1 − f) is fitted with a weighted log-linear tensor and the f
  with the smallest signal residual is kept; the grid is then refined around it.
* Single-shell data: f and the tissue tensor are not identifiable per voxel (any f trades
  against tissue diffusivity). Pasternak et al. regularise the tissue tensor field spatially.
  Here: initial f from a typical tissue diffusivity (d_t = 0.7e-3 mm²/s), f bounded so that
  the tissue MD stays in [0.3e-3, 1.0e-3] mm²/s, then alternate (i) tissue-tensor fit,
  (ii) spatial smoothing of the tissue tensors (log-Euclidean, the regularisation step) and
  (iii) a per-voxel least-squares update of f given the smoothed tissue tensor, anchored to
  the prior-based start by a Tikhonov term (without it the alternation drifts along the
  degenerate f ↔ tissue-diffusivity direction).
  **Experimental**: absolute values depend on the prior and the regularisation; use it for
  group comparisons with identical acquisitions, not as an absolute free-water measure.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .dti import design_matrix

D_ISO = 3.0e-3
TISSUE_MD_PRIOR = 0.7e-3
TISSUE_MD_RANGE = (0.3e-3, 1.0e-3)
# In pure CSF the tissue tensor can mimic free water (MD = d_iso) and every f fits equally well,
# so f = 0 is as good as f = 1. The tissue compartment is required to diffuse more slowly than
# free water (MD ≤ 0.9 d_iso); a voxel where no f satisfies this is free water (f = 1).
TISSUE_MD_MAX = 0.9 * D_ISO


@dataclass
class FWFit:
    f: np.ndarray        # (N,) free-water fraction
    tensor: np.ndarray   # (N,6) tissue tensor
    evals: np.ndarray    # (N,3)
    evecs: np.ndarray    # (N,3,3)

    @property
    def md(self):
        return self.evals.mean(-1)

    @property
    def fa(self):
        ev = self.evals
        md = ev.mean(-1, keepdims=True)
        num = np.sqrt(((ev - md) ** 2).sum(-1))
        den = np.sqrt((ev ** 2).sum(-1))
        return np.where(den > 0, np.sqrt(1.5) * num / np.where(den > 0, den, 1), 0.0).clip(0, 1)


def _eig(dt):
    dxx, dyy, dzz, dxy, dxz, dyz = dt.T
    t = np.stack([np.stack([dxx, dxy, dxz], -1), np.stack([dxy, dyy, dyz], -1), np.stack([dxz, dyz, dzz], -1)], -2)
    ev, vec = np.linalg.eigh(t)
    return ev[:, ::-1], vec[:, :, ::-1]


def _wls_tensor(st, x, s0):
    """Weighted log-linear tensor fit with S0 fixed: st (N,M) tissue signals → (N,6), predictions."""
    att = np.clip(st / s0[:, None], 1e-4, None)
    y = np.log(att)
    a = x[:, 1:]
    w = np.clip(att, 1e-2, 1.5) ** 2  # weights Ŝ² (relative), floored so every voxel stays well posed
    ata = np.einsum("nm,mi,mj->nij", w, a, a)
    ata += 1e-9 * np.trace(ata, axis1=1, axis2=2)[:, None, None] * np.eye(6)
    aty = np.einsum("nm,mi,nm->ni", w, a, y)
    d = np.linalg.solve(ata, aty[..., None])[..., 0]
    return d, s0[:, None] * np.exp(np.clip(d @ a.T, -50, 5))


def fit_fw_multishell(signals, bvals, bvecs, s0, grids=(np.linspace(0, 0.95, 20), 0.025, 0.0025)) -> FWFit:
    """Hoy et al. 2014: grid over f with a tensor fit at each f; two refinement passes."""
    s = np.asarray(signals, np.float64)
    s0 = np.maximum(np.asarray(s0, np.float64), 1e-6)
    b = np.asarray(bvals, float)
    x = design_matrix(b, bvecs)
    ew = np.exp(-b * D_ISO)
    n = len(s)

    def evaluate(fs):  # fs (N,K) → residual (N,K), tensors (N,K,6); inf where the tissue MD is unphysical
        k = fs.shape[1]
        res = np.empty((n, k))
        dts = np.empty((n, k, 6))
        for j in range(k):
            f = fs[:, j:j + 1]
            st = np.maximum((s - f * s0[:, None] * ew) / np.maximum(1 - f, 1e-3), 1e-6)
            d, pt = _wls_tensor(st, x, s0)
            pred = (1 - f) * pt + f * s0[:, None] * ew
            res[:, j] = ((s - pred) ** 2).sum(1)
            res[d[:, :3].mean(1) > TISSUE_MD_MAX, j] = np.inf
            dts[:, j] = d
        return res, dts

    def pick(fs, res, dts):
        i = res.argmin(1)
        free = ~np.isfinite(res).any(1)       # no f leaves a tissue compartment slower than free water
        i[free] = fs.shape[1] - 1              # → the largest f; set to exactly 1 below
        return fs[np.arange(n), i], dts[np.arange(n), i], free

    fs = np.broadcast_to(grids[0], (n, len(grids[0]))).copy()
    best, d, free = pick(fs, *evaluate(fs))
    for step in grids[1:]:
        fs = np.clip(best[:, None] + step * np.arange(-4, 5)[None], 0, 0.99)
        best, d, free = pick(fs, *evaluate(fs))
    # A voxel whose plain tensor (f = 0) already diffuses at ≥ 0.9 d_iso is CSF: real ventricular
    # CSF often measures faster than d_iso (pulsation, temperature) and sits on the noise floor at
    # high b, which the two-compartment fit otherwise explains with f ≈ 0 and a "tissue" tensor
    # of free-water diffusivity.
    d0, _ = _wls_tensor(np.maximum(s, 1e-6), x, s0)
    free |= d0[:, :3].mean(1) > TISSUE_MD_MAX
    best = np.where(free, 1.0, best)
    d = np.where(free[:, None], 0.0, d)
    ev, vec = _eig(d)
    return FWFit(f=best, tensor=d, evals=np.maximum(ev, 0), evecs=vec)


def fit_fw_singleshell(data4d, mask, bvals, bvecs, s0_map, iterations: int = 20, sigma_vox: float = 1.0,
                       anchor: float = 1.0, log=lambda m: None) -> tuple:
    """Single-shell free water (experimental, Pasternak-style regularisation; see module doc).

    data4d (X,Y,Z,M) restricted to the volumes used; returns (f map, tissue tensor map (X,Y,Z,6))."""
    b = np.asarray(bvals, float)
    dw = b > 50
    bsh = float(np.median(b[dw]))
    x = design_matrix(b, bvecs)
    idx = np.flatnonzero(mask.ravel())
    s = data4d.reshape(-1, data4d.shape[-1])[idx].astype(np.float64)
    s0 = np.maximum(s0_map.ravel()[idx].astype(np.float64), 1e-6)
    a = s[:, dw] / s0[:, None]                          # attenuation of the shell
    abar = np.clip(a.mean(1), 1e-4, 1)
    ew = np.exp(-bsh * D_ISO)
    # f bounds from the tissue-MD range (mean attenuation ≈ (1−f) e^{−b MD_t} + f e^{−b d_iso})
    def f_for(md_t):
        et = np.exp(-bsh * md_t)
        return np.clip((et - abar) / (et - ew), 0, 1)
    f_lo, f_hi = f_for(TISSUE_MD_RANGE[1]), f_for(TISSUE_MD_RANGE[0])
    f = np.clip(f_for(TISSUE_MD_PRIOR), f_lo, f_hi)
    f0 = f.copy()
    ewall = np.exp(-b * D_ISO)
    shape = mask.shape
    for it in range(iterations):
        st = np.maximum((s - f[:, None] * s0[:, None] * ewall) / np.maximum(1 - f[:, None], 1e-3), 1e-6)
        d, _ = _wls_tensor(st, x, s0)
        # regularisation: log-Euclidean Gaussian smoothing of the tissue-tensor field
        ev, vec = _eig(d)
        logt = np.einsum("nij,nj,nkj->nik", vec, np.log(np.maximum(ev, 1e-6)), vec)
        comp = np.zeros(shape + (6,))
        wsum = ndimage.gaussian_filter(mask.astype(float), sigma_vox)
        for c, (i, j) in enumerate(((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))):
            vol = np.zeros(mask.size)
            vol[idx] = logt[:, i, j]
            comp[..., c] = ndimage.gaussian_filter(vol.reshape(shape), sigma_vox) / np.maximum(wsum, 1e-6)
        L = comp.reshape(-1, 6)[idx]
        lt = np.stack([np.stack([L[:, 0], L[:, 3], L[:, 4]], -1), np.stack([L[:, 3], L[:, 1], L[:, 5]], -1),
                       np.stack([L[:, 4], L[:, 5], L[:, 2]], -1)], -2)
        lev, lvec = np.linalg.eigh(lt)
        tsm = np.einsum("nij,nj,nkj->nik", lvec, np.exp(lev), lvec)
        dsm = np.stack([tsm[:, 0, 0], tsm[:, 1, 1], tsm[:, 2, 2], tsm[:, 0, 1], tsm[:, 0, 2], tsm[:, 1, 2]], -1)
        # f update: least squares of S = S0[(1−f) At + f Aw] for the smoothed tissue tensor
        at = np.exp(dsm @ x[:, 1:].T)   # x[:,1:] = −b g…, so this is exp(−b gᵀDg)
        aw = ewall[None]
        am = s / s0[:, None]
        num = ((am - at) * (aw - at)).sum(1)
        den = np.maximum(((aw - at) ** 2).sum(1), 1e-12)
        # Tikhonov anchor to the prior-based start: without it the alternation slides along the
        # f ↔ tissue-diffusivity valley (bias +0.11 after 20 iterations on a phantom)
        lam = anchor * float(np.median(den))
        f_new = np.clip((num + lam * f0) / (den + lam), f_lo, f_hi)
        change = float(np.abs(f_new - f).mean())
        f = f_new
        if it % 5 == 0:
            log(f"  free water (single shell) iteration {it + 1}: mean |Δf| {change:.4f}")
        if change < 1e-4:
            break
    fmap = np.zeros(mask.size, np.float32)
    fmap[idx] = f
    tmap = np.zeros((mask.size, 6), np.float32)
    tmap[idx] = d
    return fmap.reshape(shape), tmap.reshape(shape + (6,))

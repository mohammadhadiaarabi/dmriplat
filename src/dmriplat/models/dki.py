"""Diffusion kurtosis imaging (Jensen et al., MRM 2005; Jensen & Helpern, NMR Biomed 2010).

log S(b, g) = log S0 − b gᵀDg + (b²/6) MD² Σ W_ijkl g_i g_j g_k g_l

fitted by weighted linear least squares on the log signal (Veraart et al., NeuroImage 2013;
Tabesh et al., MRM 2011 for the formulation), weights Ŝ² from an ordinary fit. Needs at
least two non-zero b-values (typically ≈1000 and 2000–3000 s/mm²). Scalar maps:

* MK  mean kurtosis: average of the apparent kurtosis K(n) over the sphere
* AK  axial kurtosis: K along the principal eigenvector
* RK  radial kurtosis: average K over the plane perpendicular to it
* MKT mean of the kurtosis tensor (Hansen et al., MRM 2013): ⅕(W1111+W2222+W3333+2W1122+2W1133+2W2233)
* KFA kurtosis fractional anisotropy (Glenn et al., NMR Biomed 2015): ‖W − MKT·I‖ / ‖W‖

Apparent kurtosis is clipped to [0, 3] for the scalar maps (implausible values come from noise
and Gibbs ringing), as in most implementations. Frame and units as in ``dti``: RAS+ world,
mm²/s, b in s/mm².
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

from .dti import design_matrix as dti_design
from .sh import fibonacci_hemisphere

DEFAULT_MAX_B = 3000.0
K_RANGE = (0.0, 3.0)

# the 15 distinct elements of a fully symmetric 4th-order tensor, as index tuples (0-based)
W_INDEX = [(0, 0, 0, 0), (1, 1, 1, 1), (2, 2, 2, 2), (0, 0, 0, 1), (0, 0, 0, 2), (0, 1, 1, 1),
           (1, 1, 1, 2), (0, 2, 2, 2), (1, 2, 2, 2), (0, 0, 1, 1), (0, 0, 2, 2), (1, 1, 2, 2),
           (0, 0, 1, 2), (0, 1, 1, 2), (0, 1, 2, 2)]
W_MULT = np.array([len(set(itertools.permutations(ix))) for ix in W_INDEX], float)  # 1,1,1,4,…,6,…,12


def w_monomials(n: np.ndarray) -> np.ndarray:
    """(…,15) multiplicity × n_i n_j n_k n_l, so that Σ W_ijkl n_i n_j n_k n_l = monomials @ w."""
    n = np.asarray(n, float)
    cols = [W_MULT[c] * n[..., i] * n[..., j] * n[..., k] * n[..., m] for c, (i, j, k, m) in enumerate(W_INDEX)]
    return np.stack(cols, -1)


def d_monomials(n: np.ndarray) -> np.ndarray:
    """(…,6) so that nᵀDn = monomials @ [Dxx,Dyy,Dzz,Dxy,Dxz,Dyz]."""
    n = np.asarray(n, float)
    x, y, z = n[..., 0], n[..., 1], n[..., 2]
    return np.stack([x * x, y * y, z * z, 2 * x * y, 2 * x * z, 2 * y * z], -1)


def design_matrix(bvals, bvecs) -> np.ndarray:
    """Columns: log S0, the six tensor terms (as dti), then 15 terms (b²/6) Σ mult·g⁴ whose
    coefficients are MD²·W."""
    b = np.asarray(bvals, float)
    return np.column_stack([dti_design(b, bvecs), (b ** 2 / 6)[:, None] * w_monomials(np.asarray(bvecs, float))])


def full_w(w15: np.ndarray) -> np.ndarray:
    """(…,15) → (…,3,3,3,3) fully symmetric tensor."""
    out = np.zeros(w15.shape[:-1] + (3, 3, 3, 3), w15.dtype)
    for c, ix in enumerate(W_INDEX):
        for p in set(itertools.permutations(ix)):
            out[(...,) + p] = w15[..., c]
    return out


def _isotropic_identity() -> np.ndarray:
    d = np.eye(3)
    return (np.einsum("ij,kl->ijkl", d, d) + np.einsum("ik,jl->ijkl", d, d) + np.einsum("il,jk->ijkl", d, d)) / 3


@dataclass
class KurtosisFit:
    dt: np.ndarray       # (N,6) tensor, mm²/s
    w: np.ndarray        # (N,15) kurtosis tensor (dimensionless)
    s0: np.ndarray       # (N,)
    evals: np.ndarray    # (N,3) descending
    evecs: np.ndarray    # (N,3,3) columns

    @property
    def md(self):
        return self.evals.mean(-1)

    def apparent_kurtosis(self, dirs: np.ndarray) -> np.ndarray:
        """K(n) for unit directions dirs (M,3) → (N,M)."""
        dn = self.dt @ d_monomials(dirs).T
        wn = self.w @ w_monomials(dirs).T
        return (self.md[:, None] ** 2) * wn / np.maximum(dn, 1e-12) ** 2

    def maps(self, n_dirs: int = 400, n_radial: int = 16) -> dict:
        lo, hi = K_RANGE
        dirs = fibonacci_hemisphere(n_dirs)
        mk = np.clip(self.apparent_kurtosis(dirs), lo, hi).mean(1)
        e1 = self.evecs[:, :, 0]
        dn1 = np.einsum("nc,nc->n", self.dt, d_monomials(e1))
        ak = (self.md ** 2) * np.einsum("nc,nc->n", self.w, w_monomials(e1)) / np.maximum(dn1, 1e-12) ** 2
        # radial: directions in the plane ⊥ e1, spanned by e2, e3
        ang = np.linspace(0, np.pi, n_radial, endpoint=False)
        e2, e3 = self.evecs[:, :, 1], self.evecs[:, :, 2]
        rk = np.zeros(len(e1))
        for a in ang:
            n = np.cos(a) * e2 + np.sin(a) * e3
            dn = np.einsum("nc,nc->n", self.dt, d_monomials(n))
            rk += np.clip((self.md ** 2) * np.einsum("nc,nc->n", self.w, w_monomials(n)) / np.maximum(dn, 1e-12) ** 2, lo, hi)
        rk /= n_radial
        w = self.w
        mkt = (w[:, 0] + w[:, 1] + w[:, 2] + 2 * (w[:, 9] + w[:, 10] + w[:, 11])) / 5
        W = full_w(w)
        iso = _isotropic_identity()
        num = np.sqrt(((W - mkt[:, None, None, None, None] * iso) ** 2).sum((1, 2, 3, 4)))
        den = np.sqrt((W ** 2).sum((1, 2, 3, 4)))
        # with (almost) no kurtosis the ratio is rounding noise over rounding noise: report 0
        kfa = np.where(den > 1e-6, num / np.where(den > 1e-6, den, 1), 0)
        return {"MK": mk, "AK": np.clip(ak, lo, hi), "RK": rk, "MKT": np.clip(mkt, lo, hi), "KFA": np.clip(kfa, 0, 1)}


def fit_dki(signals: np.ndarray, bvals, bvecs, iterations: int = 2) -> KurtosisFit:
    """signals (N, M) for the volumes to use (b ≤ ~3000). Returns per-voxel tensors."""
    x = design_matrix(bvals, bvecs)
    s = np.asarray(signals, np.float64)
    s = np.maximum(s, np.maximum(s.max(1, keepdims=True) * 1e-4, 1e-6))
    y = np.log(s)
    coef = np.linalg.lstsq(x, y.T, rcond=None)[0].T
    eye = 1e-12 * np.eye(x.shape[1])
    for _ in range(max(1, iterations)):
        wgt = np.exp(2 * np.clip(coef @ x.T, -50, 50))
        xtwx = np.einsum("nm,mi,mj->nij", wgt, x, x)
        xtwy = np.einsum("nm,mi,nm->ni", wgt, x, y)
        coef = np.linalg.solve(xtwx + eye, xtwy[..., None])[..., 0]
    dt = coef[:, 1:7]
    dxx, dyy, dzz, dxy, dxz, dyz = dt.T
    tens = np.stack([np.stack([dxx, dxy, dxz], -1), np.stack([dxy, dyy, dyz], -1), np.stack([dxz, dyz, dzz], -1)], -2)
    ev, vec = np.linalg.eigh(tens)
    ev, vec = ev[:, ::-1], vec[:, :, ::-1]
    md = ev.mean(-1)
    w = coef[:, 7:] / np.maximum(md, 1e-9)[:, None] ** 2
    return KurtosisFit(dt=dt, w=w, s0=np.exp(coef[:, 0]), evals=ev, evecs=vec)

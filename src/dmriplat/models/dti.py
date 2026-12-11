"""Diffusion tensor fitting (Basser et al., Biophys J 1994).

Weighted linear least squares on the log signal (Veraart et al., NeuroImage 2013): an
ordinary fit gives predicted signals Ŝ, which weight a second fit by Ŝ² (the variance of
log S is ≈ σ²/S²); ``iterations`` > 1 repeats the reweighting (IRLLS).

Everything is in the platform's RAS+ world frame: tensors, eigenvectors and gradient
directions. Tensor components are stored in MRtrix order (Dxx, Dyy, Dzz, Dxy, Dxz, Dyz),
in mm²/s.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DEFAULT_MAX_B = 1500.0  # the Gaussian (tensor) model fails at high b-values


@dataclass
class TensorFit:
    tensor: np.ndarray  # (X,Y,Z,6) Dxx,Dyy,Dzz,Dxy,Dxz,Dyz in mm²/s, world frame
    evals: np.ndarray  # (X,Y,Z,3) descending
    evecs: np.ndarray  # (X,Y,Z,3,3) columns = eigenvectors (world), matching evals
    s0: np.ndarray
    mask: np.ndarray
    residual_rms: np.ndarray  # per voxel RMS of (S − Ŝ) / S0 over the volumes used
    volume_residual: np.ndarray  # per volume median |S − Ŝ| / S0 inside the mask
    used: np.ndarray  # volume indices used in the fit

    @property
    def md(self):
        return self.evals.mean(-1)

    @property
    def ad(self):
        return self.evals[..., 0]

    @property
    def rd(self):
        return self.evals[..., 1:].mean(-1)

    @property
    def fa(self):
        ev = self.evals
        md = ev.mean(-1, keepdims=True)
        num = np.sqrt(((ev - md) ** 2).sum(-1))
        den = np.sqrt((ev ** 2).sum(-1))
        return np.where(den > 0, np.sqrt(1.5) * num / np.where(den > 0, den, 1), 0.0).clip(0, 1)

    @property
    def v1(self):
        return self.evecs[..., :, 0]

    def colour_fa(self, affine: np.ndarray | None = None) -> np.ndarray:
        """RGB = |v1| × FA. With an affine, colours follow the image axes (as usually
        displayed); without, they follow world x (red, L–R), y (green, A–P), z (blue, I–S)."""
        v = self.v1
        if affine is not None:
            rot = affine[:3, :3] / np.linalg.norm(affine[:3, :3], axis=0)
            v = v @ rot  # world → voxel-axis components
        return (np.abs(v) * self.fa[..., None]).clip(0, 1)


def design_matrix(bvals: np.ndarray, bvecs: np.ndarray) -> np.ndarray:
    """Rows [1, −b gx², −b gy², −b gz², −2b gx gy, −2b gx gz, −2b gy gz] for log S."""
    g, b = np.asarray(bvecs, float), np.asarray(bvals, float)
    return np.column_stack([np.ones_like(b), -b * g[:, 0] ** 2, -b * g[:, 1] ** 2, -b * g[:, 2] ** 2,
                            -2 * b * g[:, 0] * g[:, 1], -2 * b * g[:, 0] * g[:, 2],
                            -2 * b * g[:, 1] * g[:, 2]])


def fit_tensor(data: np.ndarray, bvals: np.ndarray, bvecs: np.ndarray, mask: np.ndarray,
               max_b: float | None = DEFAULT_MAX_B, iterations: int = 2,
               chunk: int = 50000) -> TensorFit:
    bvals = np.asarray(bvals, float)
    used = np.flatnonzero(bvals <= (max_b if max_b is not None else np.inf))
    if (bvals[used] > 50).sum() < 6:
        raise ValueError("fewer than 6 diffusion-weighted volumes at or below the b-value limit")
    x = design_matrix(bvals[used], bvecs[used])
    shape = data.shape[:3]
    idx = np.flatnonzero(mask.ravel())
    flat = data.reshape(-1, data.shape[3])
    out_coef = np.zeros((len(idx), 7))
    out_res = np.zeros(len(idx))
    vol_res = np.zeros((len(idx), len(used)), np.float32)
    for start in range(0, len(idx), chunk):
        sl = idx[start:start + chunk]
        s = flat[sl][:, used].astype(np.float64)
        floor = np.maximum(s.max(1, keepdims=True) * 1e-4, 1e-6)
        s = np.maximum(s, floor)
        y = np.log(s)  # (n, m)
        coef = np.linalg.lstsq(x, y.T, rcond=None)[0].T  # OLS start
        for _ in range(max(1, iterations)):
            w = np.exp(2 * (coef @ x.T))  # Ŝ²
            xtwx = np.einsum("nm,mi,mj->nij", w, x, x)
            xtwy = np.einsum("nm,mi,nm->ni", w, x, y)
            coef = np.linalg.solve(xtwx + 1e-12 * np.eye(7), xtwy[..., None])[..., 0]
        pred = np.exp(coef @ x.T)
        s0 = np.exp(coef[:, 0])
        r = (s - pred) / np.maximum(s0, 1e-6)[:, None]
        out_coef[start:start + len(sl)] = coef
        out_res[start:start + len(sl)] = np.sqrt((r ** 2).mean(1))
        vol_res[start:start + len(sl)] = np.abs(r)
    dxx, dyy, dzz, dxy, dxz, dyz = out_coef[:, 1:].T
    tens = np.stack([np.stack([dxx, dxy, dxz], -1), np.stack([dxy, dyy, dyz], -1),
                     np.stack([dxz, dyz, dzz], -1)], -2)
    ev, vec = np.linalg.eigh(tens)
    ev, vec = ev[:, ::-1], vec[:, :, ::-1]  # descending
    full = lambda arr, tail: _scatter(arr, idx, shape, tail)  # noqa: E731
    return TensorFit(tensor=full(out_coef[:, [1, 2, 3, 4, 5, 6]], (6,)), evals=full(ev, (3,)),
                     evecs=full(vec, (3, 3)), s0=full(np.exp(out_coef[:, 0]), ()),
                     mask=mask.astype(bool), residual_rms=full(out_res, ()),
                     volume_residual=np.median(vol_res, axis=0), used=used)


def _scatter(values, idx, shape, tail):
    out = np.zeros((int(np.prod(shape)),) + tail, np.float32)
    out[idx] = values
    return out.reshape(shape + tail)

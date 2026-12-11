"""Leave-one-out prediction of each diffusion volume from the others.

The signal in a voxel varies smoothly with gradient direction, so within a shell it is
well described by a low-order even spherical-harmonic (SH) series. Fitting that series to
all volumes except one predicts the missing one; for a regularised least-squares fit the
leave-one-out prediction follows exactly from the full fit through the hat matrix H:

    ŷ₋ᵢ = (ŷᵢ − Hᵢᵢ yᵢ) / (1 − Hᵢᵢ)

so one fit per shell yields every volume's prediction. (FSL eddy uses a Gaussian process
for the same purpose; both are smooth regressions on the sphere.) Regularisation is the
Laplace–Beltrami penalty of Descoteaux et al., Magn Reson Med 2007.
"""

from __future__ import annotations

import numpy as np
from scipy.special import sph_harm_y

LB_LAMBDA = 0.006


def real_sh_basis(dirs: np.ndarray, lmax: int) -> tuple[np.ndarray, np.ndarray]:
    """Even-order real, orthonormal SH basis at unit vectors (N,3). Returns (B, l per column)."""
    d = np.asarray(dirs, float)
    theta = np.arccos(np.clip(d[:, 2], -1, 1))  # polar
    phi = np.arctan2(d[:, 1], d[:, 0])  # azimuth
    cols, ls = [], []
    for l in range(0, lmax + 1, 2):
        for m in range(-l, l + 1):
            y = sph_harm_y(l, abs(m), theta, phi)
            if m < 0:
                cols.append(np.sqrt(2) * (-1) ** m * y.imag)
            elif m == 0:
                cols.append(y.real)
            else:
                cols.append(np.sqrt(2) * (-1) ** m * y.real)
            ls.append(l)
    return np.stack(cols, axis=1), np.array(ls)


def choose_lmax(n_dirs: int) -> int:
    """Largest even order whose coefficient count is at most half the directions
    (keeps leave-one-out predictions stable: Hᵢᵢ well below 1)."""
    lmax = 0
    while (lmax + 2 + 1) * (lmax + 2 + 2) // 2 <= n_dirs / 2:
        lmax += 2
    return lmax


def loo_matrix(dirs: np.ndarray, lmax: int | None = None, lam: float = LB_LAMBDA) -> np.ndarray:
    """(N, N) matrix P with P @ y = leave-one-out predictions for signals y (N, ...)."""
    n = len(dirs)
    lmax = choose_lmax(n) if lmax is None else lmax
    b, ls = real_sh_basis(dirs, lmax)
    lb = np.diag((ls * (ls + 1)) ** 2).astype(float)
    hat = b @ np.linalg.solve(b.T @ b + lam * lb, b.T)
    diag = np.diag(hat)
    if np.any(diag > 0.95):
        raise ValueError("directions too few or too clustered for leave-one-out prediction")
    # ŷ₋ᵢ = (Σⱼ Hᵢⱼ yⱼ − Hᵢᵢ yᵢ) / (1 − Hᵢᵢ)
    return (hat - np.diag(diag)) / (1 - diag)[:, None]


def prediction_operators(bvals: np.ndarray, bvecs: np.ndarray, is_b0: np.ndarray,
                         shells: list) -> np.ndarray:
    """(N, N) operator: predictions = op @ volumes (applied along the volume axis).

    b=0 volumes are predicted by the mean of the other b=0 volumes; each diffusion shell by
    its own leave-one-out SH fit. ``bvecs`` should already be rotated into the head frame.
    """
    n = len(bvals)
    op = np.zeros((n, n))
    b0 = np.flatnonzero(is_b0)
    if len(b0) > 1:
        for i in b0:
            others = b0[b0 != i]
            op[i, others] = 1.0 / len(others)
    elif len(b0) == 1:
        op[b0[0], b0[0]] = 1.0  # nothing else to predict from: the volume itself
    for shell in shells:
        idx = np.array(shell["indices"])
        if is_b0[idx[0]]:
            continue
        if len(idx) < 6:
            op[np.ix_(idx, idx)] = (np.ones((len(idx), len(idx))) - np.eye(len(idx))) / max(len(idx) - 1, 1)
            continue
        op[np.ix_(idx, idx)] = loo_matrix(bvecs[idx])
    return op

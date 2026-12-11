"""Bias-field (B1 receive inhomogeneity) correction, N4 style.

Method: Tustison NJ, Avants BB, Cook PA, et al. "N4ITK: improved N3 bias correction."
IEEE Trans Med Imaging 29:1310-1320 (2010), building on Sled JG, Zijdenbos AP, Evans AC.
"A nonparametric method for automatic correction of intensity nonuniformity in MRI
data." IEEE TMI 17:87-97 (1998). Written from the papers.

In log space the observed image is the true image plus a smooth field, so the field
blurs the intensity histogram. Each iteration deconvolves the histogram with a narrow
Gaussian (Wiener filter), maps every voxel to its expected true intensity, and fits the
difference with a smooth cubic B-spline (least squares inside the mask); the increments
accumulate into the field, which is applied to every volume.

Reference image: the field multiplies every volume alike, so it can be estimated from any
of them. MRtrix's ``dwibiascorrect ants`` uses the mean b0, but on b0 the fluid is ~4×
brighter than tissue and histogram sharpening kept absorbing the ventricles: on
ds001226 sub-CON03 it never converged and recovered a known added field with 2.2–2.6 %
error. The mean low-b diffusion-weighted image (fluid dark, grey ≈ white matter, nearly
one peak) converged in 44 iterations and recovered it with 0.1 % error, so it is the
default here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.linalg import spsolve

from .susceptibility import apply3, basis

FWHM = 0.15  # N4 default (log-intensity units)
WIENER = 0.01  # N4 default
N_BINS = 200


@dataclass
class BiasResult:
    field: np.ndarray  # multiplicative field on the full grid (median 1 inside the mask)
    iterations: list


def _sharpen_expectation(v: np.ndarray, fwhm: float = FWHM, wiener: float = WIENER,
                         bins: int = N_BINS) -> np.ndarray:
    """Expected true log-intensity for each value in v (N3 histogram sharpening)."""
    lo, hi = float(v.min()), float(v.max())
    if hi - lo < 1e-9:
        return v.copy()
    width = (hi - lo) / (bins - 1)
    h, edges = np.histogram(v, bins=bins, range=(lo - width / 2, hi + width / 2))
    centres = 0.5 * (edges[:-1] + edges[1:])
    n = 2 * bins
    sigma = fwhm / 2.3548 / width  # in bins
    k = np.arange(n)
    kernel = np.exp(-0.5 * (np.minimum(k, n - k) / sigma) ** 2)
    kernel /= kernel.sum()
    fk = np.fft.rfft(kernel)
    hp = np.zeros(n)
    hp[:bins] = h
    u = np.fft.irfft(np.fft.rfft(hp) * np.conj(fk) / (np.abs(fk) ** 2 + wiener ** 2), n)
    u = np.clip(u, 0, None)
    cp = np.zeros(n)
    cp[:bins] = centres
    num = np.fft.irfft(np.fft.rfft(u * cp) * fk, n)[:bins]
    den = np.fft.irfft(np.fft.rfft(u) * fk, n)[:bins]
    expected = np.where(den > 1e-12 * den.max(), num / np.maximum(den, 1e-300), centres)
    return np.interp(v, centres, expected)


def _spline_design(shape, spacing_vox, idx) -> tuple:
    """Sparse cubic B-spline design matrix for voxels ``idx`` (tuple of index arrays)."""
    bases = [basis(n, s) for n, s in zip(shape, spacing_vox)]
    m = [b.shape[1] for b in bases]
    per_axis = []
    for ax, b in enumerate(bases):
        sel = b[idx[ax]]  # (n_vox, m_ax)
        j = np.argsort(-np.abs(sel), axis=1)[:, :4]  # cubic: at most 4 non-zero per row
        per_axis.append((j, np.take_along_axis(sel, j, axis=1)))
    n_vox = len(idx[0])
    (jx, wx), (jy, wy), (jz, wz) = per_axis
    col = (jx[:, :, None, None] * m[1] + jy[:, None, :, None]) * m[2] + jz[:, None, None, :]
    val = wx[:, :, None, None] * wy[:, None, :, None] * wz[:, None, None, :]
    rows = np.repeat(np.arange(n_vox), 64)
    design = sparse.csr_matrix((val.reshape(-1), (rows, col.reshape(-1))), shape=(n_vox, int(np.prod(m))))
    return design, bases, tuple(m)


def n4(image: np.ndarray, mask: np.ndarray, voxel_mm, spacing_mm=(100.0,), shrink: int = 2,
       max_iter: int = 1000, tol: float = 0.0, ridge: float = 1e-4) -> BiasResult:
    """Estimate a smooth multiplicative bias field for ``image`` inside ``mask``.

    Defaults follow MRtrix's ``dwibiascorrect ants`` (100 mm spline, shrink, 1000 iterations,
    no early stop). Histogram sharpening converges slowly: each step is small while progress
    continues, so stopping on a small step ended runs early (a known field recovered with
    correlation 0.76–0.91 after ~50 iterations vs 0.99–1.00 after 1000).
    """
    vs = np.asarray(voxel_mm, float)
    img = np.asarray(image, float)
    m = mask.astype(bool) & (img > 0) & np.isfinite(img)
    if m.sum() < 100:
        raise ValueError("mask too small for bias estimation")
    # downsample by block-averaging (N4's shrink factor)
    s = max(1, int(shrink))
    crop = tuple(slice(0, (n // s) * s) for n in img.shape)
    shp = tuple(n // s for n in img[crop].shape)
    # average only voxels inside the mask: averaging in background darkened edge blocks,
    # which the fit then took for bias (recovery 0.90 → 0.98 in testing)
    blk = lambda a: a[crop].reshape(shp[0], s, shp[1], s, shp[2], s).sum((1, 3, 5))  # noqa: E731
    cnt = blk(m.astype(float))
    img_s = np.where(cnt > 0, blk(np.where(m, img, 0.0)) / np.maximum(cnt, 1), 0.0)
    m_s = (cnt / s ** 3 > 0.5) & (img_s > 0)
    vs_s = vs * s
    idx = np.nonzero(m_s)
    v0 = np.log(img_s[idx])
    log_field = np.zeros(len(v0))
    history = []
    coef_total = None
    for spacing in spacing_mm:
        design, bases, ncoef = _spline_design(shp, spacing / vs_s, idx)
        gram = (design.T @ design).tocsc()
        gram = gram + ridge * gram.diagonal().mean() * sparse.identity(gram.shape[0], format="csc")
        level_coef = np.zeros(gram.shape[0])
        for it in range(max_iter):
            v = v0 - log_field
            resid = v - _sharpen_expectation(v)
            inc = spsolve(gram, design.T @ resid)
            step = design @ inc
            log_field = log_field + step
            level_coef += inc
            change = float(np.std(step) / max(np.std(log_field), 1e-12))
            if it == max_iter - 1 or change < tol:
                history.append({"spacing_mm": spacing, "iterations": it + 1, "last_change": change})
                break
        # evaluate this level's field on the full-resolution grid (same knots, in mm)
        coef3 = level_coef.reshape(ncoef)
        f_full = _evaluate_on_full(coef3, shp, s, img.shape, spacing / vs_s)
        coef_total = f_full if coef_total is None else coef_total + f_full
    # Outside the mask the spline has no data and extrapolates freely: on ds001226 sub-CON03
    # it reached 1e-7…2e5 in the background, so dividing blew the background up to 1e4 and
    # the downstream brain mask collapsed. Take each outside voxel's field from the nearest
    # inside voxel instead (bounded, continuous at the mask edge).
    _, nearest = ndimage.distance_transform_edt(~m, sampling=vs, return_indices=True)
    coef_total = coef_total[tuple(nearest)]
    field = np.exp(coef_total)
    field /= np.median(field[m])
    return BiasResult(field=field, iterations=history)


def _evaluate_on_full(coef3, small_shape, s, full_shape, spacing_small) -> np.ndarray:
    """Evaluate a spline defined on the shrunk grid at full-resolution voxel centres."""
    mats = []
    for ax in range(3):
        n_small, n_full = small_shape[ax], full_shape[ax]
        sp = float(max(spacing_small[ax], 1.0))
        m = coef3.shape[ax]
        knots = (n_small - 1) / 2 + (np.arange(m) - (m - 1) / 2) * sp
        # full voxel i sits at shrunk coordinate (i - (s-1)/2) / s
        pos = (np.arange(n_full) - (s - 1) / 2) / s
        t = (pos[:, None] - knots[None, :]) / sp
        a = np.abs(t)
        b = np.zeros_like(a)
        one = a < 1
        b[one] = 2 / 3 - a[one] ** 2 + a[one] ** 3 / 2
        two = (a >= 1) & (a < 2)
        b[two] = (2 - a[two]) ** 3 / 6
        mats.append(b)
    return apply3(mats[0], mats[1], mats[2], coef3)


def correct(data: np.ndarray, field: np.ndarray) -> np.ndarray:
    """Divide every volume by the field."""
    f = np.where(field > 1e-3, field, 1.0)
    return (data / (f[..., None] if data.ndim == 4 else f)).astype(np.float32)


def reference_image(data: np.ndarray, bvals: np.ndarray, b0_threshold: float = 50.0,
                    max_b: float = 1500.0) -> tuple[np.ndarray, str]:
    """Mean of the diffusion-weighted volumes with b ≤ max_b (lowest shell if none), else mean b0."""
    dw = (bvals > b0_threshold) & (bvals <= max_b)
    if not dw.any() and (bvals > b0_threshold).any():
        lowest = bvals[bvals > b0_threshold].min()
        dw = np.abs(bvals - lowest) < 100
    if dw.any():
        return data[..., dw].mean(-1), f"mean of {int(dw.sum())} diffusion-weighted volumes (b ≤ {max_b:g})"
    return data[..., bvals <= b0_threshold].mean(-1), "mean b0 (no diffusion-weighted volumes)"

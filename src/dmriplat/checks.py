"""Consistency checks between an image and its gradient table."""

from __future__ import annotations

import numpy as np

from .findings import Finding
from .gradients import GradientTable
from .image import DWImage

NORM_TOLERANCE = 0.02  # relative deviation of raw bvec length from 1 that triggers a warning
MIN_DIRS_TENSOR = 6


def check_dataset(image: DWImage, grad: GradientTable, b0_reference: bool = False) -> list[Finding]:
    """Validate image/gradient consistency.

    ``b0_reference=True`` is for b=0-only scans used for distortion correction
    (e.g. a reverse phase-encoded b0): having no diffusion weighting is expected.
    """
    out: list[Finding] = []
    if b0_reference and len(image.shape) == 3:
        return out

    if len(image.shape) != 4:
        out.append(Finding("error", "not_4d",
                           f"Expected a 4D diffusion series but the image is {len(image.shape)}D "
                           f"{image.shape}."))
        return out
    if image.n_volumes != grad.n:
        out.append(Finding("error", "count_mismatch",
                           f"The image has {image.n_volumes} volumes but the gradient table has "
                           f"{grad.n} entries. They must match one-to-one."))
        return out

    if np.any(grad.bvals < 0):
        out.append(Finding("error", "negative_bval", "The b-value file contains negative values."))

    bmax = float(grad.bvals.max())
    if 0 < bmax < 20:
        out.append(Finding("warning", "bval_units",
                           f"The largest b-value is {bmax:g}. That looks like ms/µm² rather than "
                           "s/mm²; multiply by 1000 if so."))
    elif bmax > 20000:
        out.append(Finding("warning", "bval_units",
                           f"The largest b-value is {bmax:g} s/mm², unusually high for in-vivo data. "
                           "Check the units."))

    n_b0 = int(grad.is_b0.sum())
    if n_b0 == 0:
        out.append(Finding("warning", "no_b0",
                           f"No volume has b ≤ {grad.b0_threshold:g} s/mm². Most methods need at "
                           "least one b=0 reference."))
    if b0_reference:
        if n_b0 != grad.n:
            out.append(Finding("warning", "reference_has_dwi",
                               f"Imported as a b=0 reference scan, but {grad.n - n_b0} volume(s) "
                               "are diffusion-weighted; only the b=0 volumes will be used."))
        return out
    if n_b0 == grad.n:
        out.append(Finding("error", "no_dwi",
                           "Every volume is b=0; there is no diffusion weighting. If this is a "
                           "reverse phase-encoded reference scan, import it with --b0-reference."))

    dw = ~grad.is_b0
    zero_dirs = dw & (grad.raw_norms < 1e-6)
    if zero_dirs.any():
        out.append(Finding("error", "dw_without_direction",
                           f"{int(zero_dirs.sum())} diffusion-weighted volume(s) have a zero "
                           "direction vector: " + _idx(zero_dirs)))
    off = dw & ~zero_dirs & (np.abs(grad.raw_norms - 1) > NORM_TOLERANCE)
    if off.any():
        out.append(Finding(
            "warning", "bvec_not_unit",
            f"{int(off.sum())} direction vector(s) are not unit length (lengths "
            f"{grad.raw_norms[off].min():.3f}–{grad.raw_norms[off].max():.3f}). Directions were "
            "normalised. Some scanners encode reduced b-values this way (b_actual = b × length²); "
            "if so, rescale the b-values."))
    b0_with_dir = grad.is_b0 & (grad.raw_norms > 1e-6) & (grad.bvals > 0)
    if b0_with_dir.any():
        out.append(Finding("info", "b0_with_direction",
                           f"{int(b0_with_dir.sum())} low-b volume(s) (b ≤ {grad.b0_threshold:g}) "
                           "carry a direction; they are treated as b=0."))

    for shell in grad.shells():
        if shell["b"] <= grad.b0_threshold:
            continue
        dirs = grad.bvecs[shell["indices"]]
        n_unique = _unique_axes(dirs)
        if n_unique < MIN_DIRS_TENSOR:
            out.append(Finding("warning", "few_directions",
                               f"Shell b≈{shell['b']:g} has only {n_unique} distinct directions; "
                               f"at least {MIN_DIRS_TENSOR} are needed to fit a tensor."))
        spread = _hemisphere_coverage(dirs)
        if n_unique >= MIN_DIRS_TENSOR and spread < 0.5:
            out.append(Finding("warning", "poor_coverage",
                               f"Directions in shell b≈{shell['b']:g} are clustered rather than "
                               "spread over the sphere; orientation estimates will be biased."))
    return out


def check_data_values(image: DWImage, grad: GradientTable) -> list[Finding]:
    """Per-volume intensity checks (reads data one volume at a time)."""
    out: list[Finding] = []
    bad, neg, empty = [], [], []
    for v in range(image.n_volumes):
        vol = image.get_volume(v)
        if not np.all(np.isfinite(vol)):
            bad.append(v)
        if np.nanmin(vol) < 0:
            neg.append(v)
        if np.nanmax(vol) <= 0:
            empty.append(v)
    if bad:
        out.append(Finding("warning", "nonfinite_voxels",
                           f"{len(bad)} volume(s) contain NaN/Inf voxels: {bad[:10]}"))
    if empty:
        out.append(Finding("error", "empty_volume",
                           f"{len(empty)} volume(s) are entirely zero: {empty[:10]}"))
    if neg:
        out.append(Finding("info", "negative_values",
                           f"{len(neg)} volume(s) contain negative intensities (common after "
                           "some reconstructions or interpolation)."))
    return out


def _idx(mask: np.ndarray) -> str:
    idx = np.flatnonzero(mask)
    s = ", ".join(map(str, idx[:10]))
    return s + (" …" if len(idx) > 10 else "")


def _unique_axes(dirs: np.ndarray, tol_deg: float = 1.0) -> int:
    """Number of distinct orientations, treating v and -v as the same axis."""
    keep: list[np.ndarray] = []
    cos_tol = np.cos(np.radians(tol_deg))
    for d in dirs:
        if not keep or np.max(np.abs(np.array(keep) @ d)) < cos_tol:
            keep.append(d)
    return len(keep)


def _hemisphere_coverage(dirs: np.ndarray) -> float:
    """1 for directions spread evenly over the sphere, near 0 if all point the same way.

    Uses the eigenvalues of the scatter matrix sum(d d^T): even coverage gives
    three equal eigenvalues; the ratio smallest/largest measures spread.
    """
    scatter = dirs.T @ dirs
    ev = np.linalg.eigvalsh(scatter)
    return float(ev[0] / ev[-1]) if ev[-1] > 0 else 0.0

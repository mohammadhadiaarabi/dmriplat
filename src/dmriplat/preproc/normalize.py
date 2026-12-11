"""Inter-scan intensity normalisation.

Two estimators, for two situations:

* ``gain_to_reference`` - separate diffusion runs with the same distortion. Following
  PreQual (Cai et al., Magn Reson Med 2021), the gain maximises the intersection of the
  intensity histograms of each scan's masked mean b0. Histograms are normalised to unit
  area, so scans whose masks differ in size still compare fairly.
* ``gain_by_signal_conservation`` - scans with *different* distortion (reversed phase
  encoding). Their histograms legitimately differ (signal piles up in one and spreads in
  the other), which biased the histogram method by 4-7 % in testing. Distortion moves
  signal without creating or destroying it, so the ratio of total signal over a region
  containing the whole head gives the gain directly.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.optimize import minimize_scalar

N_BINS = 1000


def _intersection(ref: np.ndarray, moving: np.ndarray, gain: float, top: float) -> float:
    bins = np.linspace(0, top, N_BINS + 1)
    h_ref, _ = np.histogram(ref, bins=bins)
    h_mov, _ = np.histogram(moving * gain, bins=bins)
    h_ref = h_ref / max(h_ref.sum(), 1)
    h_mov = h_mov / max(h_mov.sum(), 1)
    return float(np.minimum(h_ref, h_mov).sum())


def gain_to_reference(reference: np.ndarray, moving: np.ndarray) -> tuple[float, float]:
    """Gain g such that g × moving best matches reference; returns (g, histogram overlap 0–1).

    Inputs are the intensities inside each scan's own mask (1D arrays, any lengths).
    """
    ref = np.asarray(reference, float).ravel()
    mov = np.asarray(moving, float).ravel()
    ref, mov = ref[np.isfinite(ref) & (ref > 0)], mov[np.isfinite(mov) & (mov > 0)]
    if ref.size < 100 or mov.size < 100:
        raise ValueError("too few voxels to estimate an intensity gain")
    start = np.median(ref) / np.median(mov)
    top = 1.5 * max(np.percentile(ref, 99.9), np.percentile(mov, 99.9) * start * 4)
    log_grid = np.log(start) + np.linspace(np.log(0.25), np.log(4), 161)
    scores = [_intersection(ref, mov, np.exp(lg), top) for lg in log_grid]
    i = int(np.argmax(scores))
    lo, hi = log_grid[max(i - 1, 0)], log_grid[min(i + 1, len(log_grid) - 1)]
    res = minimize_scalar(lambda lg: -_intersection(ref, mov, np.exp(lg), top),
                          bounds=(lo, hi), method="bounded", options={"xatol": 1e-4})
    best = float(np.exp(res.x)) if -res.fun >= scores[i] else float(np.exp(log_grid[i]))
    return best, _intersection(ref, mov, best, top)


def gain_by_signal_conservation(reference: np.ndarray, moving: np.ndarray, head_mask: np.ndarray,
                                margin_vox: int = 6) -> float:
    """Gain g with g × moving matching reference, from total signal (3D images, same grid).

    The head mask is dilated by ``margin_vox`` so signal displaced outward is still counted;
    the background noise floor (median outside, which is non-zero for magnitude data) is
    subtracted from every voxel first.
    """
    region = ndimage.binary_dilation(head_mask, iterations=margin_vox)
    background = ~ndimage.binary_dilation(region, iterations=3)
    if background.sum() < 100:  # head fills the field of view: no floor estimate possible
        floor_r = floor_m = 0.0
    else:
        floor_r = float(np.median(reference[background]))
        floor_m = float(np.median(moving[background]))
    total_m = float((moving[region] - floor_m).sum())
    if total_m <= 0:
        raise ValueError("no signal in the moving image")
    return float((reference[region] - floor_r).sum()) / total_m

"""T1 preparation: template alignment, brain mask, bias correction, intensity normalisation.

Reproduces, without FreeSurfer, the T1 input the Synb0-DisCo network was trained on:
FreeSurfer's non-uniformity correction followed by normalisation of white matter to an
intensity of 110 (mri_normalize's target), stored as 0–255.

* Template alignment: 12-parameter affine to the MNI ICBM 2009c template (mutual
  information, dmriplat.register).
* Brain mask: the template's brain region mapped back to the T1 (affine accuracy, then
  dilated); adequate for bias estimation and for b0↔T1 registration, not for morphometry.
* Bias field: estimated iteratively from white-matter voxels by normalised Gaussian
  smoothing of log intensity (the smooth multiplicative field idea of N3, Sled et al.,
  IEEE TMI 1998), which also extrapolates smoothly outside the brain.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .register import Registration, register, resample

WM_TARGET = 110.0


@dataclass
class PreparedT1:
    normalised: np.ndarray  # bias-corrected, WM = 110, clipped to 0-255, T1 grid
    brain_mask: np.ndarray  # T1 grid
    to_template: Registration  # template world → T1 world (12 dof)
    bias: np.ndarray  # multiplicative bias field that was removed
    wm_mask: np.ndarray


def _kmeans_1d(values: np.ndarray, k: int = 3, iters: int = 50) -> np.ndarray:
    centres = np.percentile(values, np.linspace(15, 85, k))
    for _ in range(iters):
        lab = np.argmin(np.abs(values[:, None] - centres[None]), axis=1)
        new = np.array([values[lab == i].mean() if np.any(lab == i) else centres[i] for i in range(k)])
        if np.allclose(new, centres):
            break
        centres = new
    return np.sort(centres)


def _normalised_smooth(values: np.ndarray, weights: np.ndarray, sigma_vox) -> np.ndarray:
    num = ndimage.gaussian_filter(values * weights, sigma_vox)
    den = ndimage.gaussian_filter(weights.astype(float), sigma_vox)
    return num / np.maximum(den, 1e-6 * den.max())


def bias_correct(t1: np.ndarray, brain: np.ndarray, voxel_mm, sigmas_mm=(40, 30, 20, 20)):
    """Return (corrected image, bias field, white-matter mask)."""
    img = np.clip(np.asarray(t1, float), 0, None)
    vs = np.asarray(voxel_mm, float)
    log_img = np.log(np.maximum(img, 1e-3))
    log_bias = np.zeros_like(img)
    wm = brain
    for sigma in sigmas_mm:
        corr = img * np.exp(-log_bias)
        c = _kmeans_1d(corr[brain])  # CSF, GM, WM intensity centres
        wm_lo = (c[1] + c[2]) / 2
        wm_hi = c[2] + 1.5 * (c[2] - c[1])
        wm = brain & (corr > wm_lo) & (corr < wm_hi)
        wm = ndimage.binary_erosion(wm)  # avoid partial-volume edges
        target = np.log(np.median(corr[wm]))
        # residual bias seen on WM, accumulated into the total field
        resid = np.where(wm, log_img - log_bias - target, 0.0)
        log_bias += _normalised_smooth(resid, wm.astype(float), sigma / 2.3548 / vs)
    log_bias -= np.median(log_bias[wm])
    bias = np.exp(log_bias)
    return img / bias, bias, wm


def prepare_t1(t1: np.ndarray, t1_affine: np.ndarray, template: np.ndarray,
               template_affine: np.ndarray, template_brain: np.ndarray,
               log=None) -> PreparedT1:
    vs = np.linalg.norm(t1_affine[:3, :3], axis=0)
    # template at 2 mm for a fast, robust affine fit
    tpl_aff2 = template_affine.copy()
    tpl_aff2[:3, :3] *= 2
    shape2 = tuple(int(s) for s in np.ceil(np.array(template.shape) / 2))
    tpl2 = resample(template, template_affine, shape2, tpl_aff2, order=1)
    tpl_brain2 = resample(template_brain, template_affine, shape2, tpl_aff2, order=1) > 0.5
    head2 = ndimage.binary_dilation(tpl2 > 0.15 * np.percentile(tpl2, 99), iterations=1)
    reg = register(tpl2, tpl_aff2, t1, t1_affine, dof=12, fixed_mask=head2)
    if log:
        log(f"T1 → template affine: NMI {reg.history[-1]['nmi']:.3f}")
    # template brain → T1 grid: sample template at inv(T)·x for T1 points x
    brain = resample(template_brain.astype(float), template_affine, t1.shape, t1_affine,
                     np.linalg.inv(reg.matrix), order=1) > 0.5
    brain = ndimage.binary_dilation(brain, iterations=max(1, int(round(2 / vs.min()))))
    corrected, bias, wm = bias_correct(t1, brain, vs)
    scale = WM_TARGET / np.median(corrected[wm])
    normalised = np.clip(corrected * scale, 0, 255)
    return PreparedT1(normalised=normalised, brain_mask=brain, to_template=reg, bias=bias,
                      wm_mask=wm)


def bias_correct_test_field(shape, strength: float = 0.3) -> np.ndarray:
    """Smooth multiplicative field for tests (±strength), like a receive-coil profile."""
    i, j, k = np.indices(shape, dtype=float)
    c = (np.array(shape) - 1) / 2
    f = (0.6 * (i - c[0]) / shape[0] + 0.8 * (j - c[1]) / shape[1]
         - 0.5 * ((k - c[2]) / shape[2]) ** 2 * 4)
    return np.exp(strength * f / np.abs(f).max())

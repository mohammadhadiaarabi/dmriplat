"""Susceptibility correction without a reverse phase-encoded scan: register the b0 to the
subject's own T1, deforming only along the phase-encoding axis.

The T1 is undistorted, so it shows where the b0's anatomy should be. Steps:
  1. rigid alignment of the T1 to the mean b0 (mutual information), T1 resampled onto the b0 grid;
  2. the T1's contrast is inverted inside the brain (CSF bright, white matter dark), so that it
     resembles a b0;
  3. a displacement d(x) along the phase-encoding axis only is estimated so that
     b0(x + d(x)) matches the inverted T1, by maximising local normalised cross-correlation
     (greedy, coarse to fine), with strong Gaussian smoothing of the field (susceptibility
     fields are smooth);
  4. the field is applied to every volume with Jacobian intensity modulation.

The same idea is the "fieldmap-less" (SyN-SDC) option of fMRIPrep / SDCFlows, written here
from the method: deformable registration restricted to the PE axis, and an inverted T1 as the
target. Validation (docs/VALIDATION.md): OpenNeuro ds001226, whose subjects also have a
reverse phase-encoded scan for an independent reference.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from .gradcheck import brain_mask
from .preproc.susceptibility import FieldEstimate
from .register import nmi, register, resample

# (image smoothing σ in voxels, iterations, scale): coarse to fine
LEVELS = ((3.0, 100, 1), (2.0, 70, 1), (1.0, 50, 1), (0.0, 20, 1))
# (a multi-scale schedule, scales 6/4/2/1, was tried on ds001226 CON01 and did slightly worse)
CC_RADIUS = 4            # local-correlation window: (2r+1)^3 voxels
STEP_VOX = 0.25          # largest update per iteration, voxels
SIGMA_UPDATE = 3.0       # smoothing of each update (voxels); ANTs SyN "update variance" 9
SIGMA_FIELD = 2.0        # smoothing of the accumulated field (voxels); ANTs "total variance" 4
MAX_SHIFT_MM = 20.0      # hard limit on |d|


@dataclass
class T1RouteResult:
    estimate: FieldEstimate
    t1_on_b0: np.ndarray          # T1 rigidly aligned and resampled onto the b0 grid
    target: np.ndarray            # inverted T1 used as the registration target
    mask: np.ndarray
    rigid: dict
    history: list = field(default_factory=list)


def invert_t1(t1_on_b0: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """T1 contrast → b0-like contrast: high − clip(T1), inside the mask (2nd–98th percentiles)."""
    v = t1_on_b0[mask]
    lo, hi = np.percentile(v, [2, 98])
    return np.where(mask, hi - np.clip(t1_on_b0, lo, hi), 0.0)


def _shift(vol_coef, idx, pos, p, shape):
    c = list(idx)
    c[p] = pos
    return ndimage.map_coordinates(vol_coef, c, order=3, prefilter=False, mode="nearest").reshape(shape)


def _local_cc_force(f, m, mask, r):
    """Gradient of the local normalised cross-correlation with respect to the moving image's
    intensities (Avants et al., Med Image Anal 2008), on windows of (2r+1)^3 voxels."""
    size = 2 * r + 1
    mu_f = ndimage.uniform_filter(f, size)
    mu_m = ndimage.uniform_filter(m, size)
    fc, mc = f - mu_f, m - mu_m
    sfm = ndimage.uniform_filter(fc * mc, size)
    sff = ndimage.uniform_filter(fc * fc, size)
    smm = ndimage.uniform_filter(mc * mc, size)
    ok = (sff > 1e-8) & (smm > 1e-8) & mask
    denom = np.where(ok, sff * smm, 1.0)
    dcc = np.where(ok, 2 * sfm / denom * (fc - sfm / np.where(ok, smm, 1.0) * mc), 0.0)
    cc = np.where(ok, sfm * sfm / denom, 0.0)
    return dcc, float(cc[ok].mean()) if ok.any() else 0.0


def register_along_pe(fixed: np.ndarray, moving: np.ndarray, pe_axis: int, voxel_mm, mask: np.ndarray,
                      levels=LEVELS, log=lambda m: None):
    """Displacement d (voxels, along ``pe_axis``) with moving(x + d) ≈ fixed(x) in local
    correlation. Greedy gradient ascent; each update and the field are Gaussian-smoothed."""
    p = pe_axis
    shape = fixed.shape
    idx = tuple(np.indices(shape).reshape(3, -1).astype(float))
    d = np.zeros(shape)
    limit = MAX_SHIFT_MM / float(np.asarray(voxel_mm)[p])
    sc_f = np.percentile(fixed[mask], 99) or 1.0
    sc_m = np.percentile(moving[mask], 99) or 1.0
    history = []
    for sigma, iters, scale in levels:
        # ``scale`` stands in for the shrink factor of a multi-resolution scheme: the window, the
        # smoothing of update and field, and the step grow with it, so coarse levels fit only the
        # large-scale field (ANTs works on images shrunk 6×, 4×, 2×, 1× with the same settings)
        f = ndimage.gaussian_filter(fixed / sc_f, sigma) if sigma > 0 else fixed / sc_f
        m_s = ndimage.gaussian_filter(moving / sc_m, sigma) if sigma > 0 else moving / sc_m
        coef = ndimage.spline_filter(m_s, order=3)
        r = max(CC_RADIUS, int(round(CC_RADIUS * scale / 2)))
        cc = 0.0
        for _ in range(iters):
            m = _shift(coef, idx, idx[p] + d.ravel(), p, shape)
            dcc, cc = _local_cc_force(f, m, mask, r)
            grad = np.gradient(m, axis=p)
            upd = ndimage.gaussian_filter(dcc * grad, SIGMA_UPDATE * scale)
            peak = np.abs(upd[mask]).max() if mask.any() else 0.0
            if peak <= 0:
                break
            d = d + upd * (STEP_VOX * scale / peak)
            d = np.clip(ndimage.gaussian_filter(d, SIGMA_FIELD * scale), -limit, limit)
        history.append({"smoothing_vox": sigma, "scale": scale, "iterations": iters, "local_cc": round(cc, 4)})
        log(f"   PE-axis registration, smoothing {sigma:g} voxels: local correlation {cc:.3f}")
    return d, history


def estimate_from_t1(b0: np.ndarray, b0_affine: np.ndarray, dwi_mean: np.ndarray,
                     t1: np.ndarray, t1_affine: np.ndarray, pe_axis: int, pe_sign: int,
                     readout_time: float | None, log=print) -> T1RouteResult:
    """Field estimate for the main series from its mean b0 and the subject's T1.

    ``dwi_mean``: mean of the diffusion-weighted volumes (or of all volumes), for the brain
    mask; the b0 alone gives a mask that misses much of the brain at this contrast."""
    vs = np.sqrt((b0_affine[:3, :3] ** 2).sum(0))
    mask = brain_mask(dwi_mean).astype(bool)
    log("aligning the T1 to the b0 (rigid, mutual information)…")
    reg = register(b0, b0_affine, t1, t1_affine, dof=6, fixed_mask=mask, metric=nmi,
                   ignore_outside=True)
    t1_on_b0 = resample(t1, t1_affine, b0.shape, b0_affine, reg.matrix, order=1)
    inside = resample(np.ones(t1.shape, np.float32), t1_affine, b0.shape, b0_affine, reg.matrix,
                      order=0) > 0.5
    rigid = {"translation_mm": np.round(reg.translation_mm, 2).tolist(),
             "rotation_deg": np.round(reg.rotation_deg, 2).tolist(),
             "similarity": round(reg.history[-1]["similarity"], 4)}
    region = ndimage.binary_dilation(mask, iterations=2) & inside
    target = invert_t1(t1_on_b0, region)
    log("registering the b0 to the inverted T1 along the phase-encoding axis…")
    d, hist = register_along_pe(target, b0, pe_axis, vs, region, log=log)
    # FieldEstimate convention: corrected(x) = data(x + a·g) with a = polarity·(readout/t_ref);
    # here t_ref = the main readout, so a = pe_sign and g = pe_sign·d
    g = pe_sign * d
    est = FieldEstimate(displacement=g, displacement_dp=np.gradient(g, axis=pe_axis), pe_axis=pe_axis,
                        t_ref=readout_time if readout_time else None, history=hist)
    return T1RouteResult(estimate=est, t1_on_b0=t1_on_b0, target=target, mask=mask, rigid=rigid,
                         history=hist)

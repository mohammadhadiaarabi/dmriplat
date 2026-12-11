"""Automatic detection of flipped or swapped gradient axes.

Approach (Jeurissen et al., 2014, Med Image Anal 18:953; the idea behind
MRtrix3's dwigradcheck): if the gradient axes are wrong, fibre orientations
are wrong, so streamlines quickly leave the fibre bundles and stay short.
Every one of the 24 possible axis permutation/flip combinations is tried and
the one giving the longest mean streamline length is reported.

Efficiency trick (exact, not an approximation): relabelling gradients by an
orthogonal matrix M changes the least-squares tensor to M D Mᵀ, so the
principal eigenvector simply becomes M v1. The tensor is fitted once and only
the cheap tracking step is repeated for each candidate.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from .findings import Finding
from .gradients import GradientTable
from .image import DWImage

DTI_MAX_B = 1600.0  # s/mm^2; tensor fit uses b=0 plus shells up to this value when available
SEED_FA = 0.4
STOP_FA = 0.15
MAX_ANGLE_DEG = 45.0
MAX_LENGTH_MM = 250.0
RATIO_FLAG = 1.10  # best candidate must beat the current table by >10% to be called a fix
MIN_USEFUL_LENGTH_MM = 8.0

_AXIS = "xyz"


@dataclass
class Candidate:
    matrix_voxel: np.ndarray  # signed permutation in voxel-axis frame
    matrix_world: np.ndarray  # same operation expressed in world frame
    matrix_fsl: np.ndarray  # same operation expressed on the FSL .bvec rows
    mean_length_mm: float = 0.0

    @property
    def is_identity(self) -> bool:
        return bool(np.allclose(self.matrix_voxel, np.eye(3)))

    @property
    def label(self) -> str:
        """How to edit an FSL .bvec file, e.g. 'x′=−x' or 'x′=y, y′=x'."""
        if self.is_identity:
            return "unchanged"
        parts = []
        for r in range(3):
            c = int(np.argmax(np.abs(self.matrix_fsl[r])))
            sign = "−" if self.matrix_fsl[r, c] < 0 else ""
            if c != r or sign:
                parts.append(f"{_AXIS[r]}′={sign}{_AXIS[c]}")
        return ", ".join(parts)

    @property
    def instruction(self) -> str:
        if self.is_identity:
            return "No change needed."
        steps = []
        for r in range(3):
            c = int(np.argmax(np.abs(self.matrix_fsl[r])))
            neg = self.matrix_fsl[r, c] < 0
            if c == r and neg:
                steps.append(f"negate row {r + 1} ({_AXIS[r]})")
            elif c != r:
                steps.append(f"row {r + 1} becomes {'minus ' if neg else ''}old row {c + 1} ({_AXIS[c]})")
        return "In the .bvec file: " + "; ".join(steps) + "."


@dataclass
class GradCheckResult:
    status: str  # "ok", "likely_wrong", "inconclusive"
    best: Candidate
    current: Candidate
    candidates: list = field(default_factory=list)
    n_seeds: int = 0
    finding: Finding | None = None

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "best": self.best.label,
            "best_instruction": self.best.instruction,
            "current_mean_length_mm": round(self.current.mean_length_mm, 2),
            "best_mean_length_mm": round(self.best.mean_length_mm, 2),
            "n_seeds": self.n_seeds,
            "ranking": [{"transform": c.label, "mean_length_mm": round(c.mean_length_mm, 2)}
                        for c in sorted(self.candidates, key=lambda c: -c.mean_length_mm)],
        }


# --------------------------------------------------------------------------- helpers
def otsu_threshold(values: np.ndarray, bins: int = 256) -> float:
    hist, edges = np.histogram(values, bins=bins)
    centres = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * centres)
    mean0 = m0 / np.maximum(w0, 1)
    mean1 = (m0[-1] - m0) / np.maximum(w1, 1)
    between = w0 * w1 * (mean0 - mean1) ** 2
    return float(centres[np.argmax(between)])


def brain_mask(reference: np.ndarray) -> np.ndarray:
    """Rough brain mask from a b=0 image: Otsu threshold, largest component, holes filled."""
    vals = reference[np.isfinite(reference) & (reference > 0)]
    if vals.size == 0:
        return np.zeros(reference.shape, bool)
    mask = reference > otsu_threshold(vals)
    mask = ndimage.binary_opening(mask, iterations=1)
    labels, n = ndimage.label(mask)
    if n > 1:
        sizes = ndimage.sum(mask, labels, range(1, n + 1))
        mask = labels == (1 + int(np.argmax(sizes)))
    mask = ndimage.binary_closing(mask, iterations=2)
    mask = ndimage.binary_fill_holes(mask)
    # Ventricles are dark on diffusion-weighted images and, in 3D, connect to the fluid
    # around the brain, so 3D hole filling leaves them out. Fill 2D holes slice by slice
    # in all three orientations to bring them back (found on ds001226).
    for axis in range(3):
        moved = np.moveaxis(mask, axis, 0)
        filled = np.stack([ndimage.binary_fill_holes(s) for s in moved])
        mask = np.moveaxis(filled, 0, axis)
    return mask


def brain_mask_full(reference: np.ndarray, sigma_vox: float = 6.0, low: float = 0.8) -> np.ndarray:
    """Brain mask that keeps the brain stem and cerebellum when the receive coil leaves the
    posterior fossa dark. The image is divided by its smoothed level inside the rough mask
    (a crude bias correction), then thresholded with hysteresis: Otsu marks the core and any
    region above `low` × Otsu that touches the core is kept. On ds001226 sub-CON01 the plain
    Otsu mask left out 82% of the brain stem and 57% of the right cerebellar white matter;
    this one keeps 96% and 100% (Dice with the T1 brain 0.927 → 0.956)."""
    m0 = brain_mask(reference)
    if not m0.any():
        return m0
    ref = np.where(np.isfinite(reference), reference, 0).astype(np.float64)
    num = ndimage.gaussian_filter(np.where(m0, ref, 0), sigma_vox)
    den = ndimage.gaussian_filter(m0.astype(np.float64), sigma_vox)
    level = np.where(den > 0.05, num / np.maximum(den, 1e-6), 0)
    med = float(np.median(ref[m0]))
    norm = np.where(den > 0.05, ref / np.maximum(level, 0.2 * med) * med, 0)
    vals = norm[norm > 0]
    if vals.size == 0:
        return m0
    th = otsu_threshold(vals)
    core = brain_mask(norm)
    cand = ndimage.binary_opening(norm > low * th, iterations=1)
    lab, _ = ndimage.label(cand)
    keep = np.unique(lab[core & cand])
    mask = np.isin(lab, keep[keep > 0]) | core | m0
    mask = ndimage.binary_closing(mask, iterations=2)
    mask = ndimage.binary_fill_holes(mask)
    for axis in range(3):
        moved = np.moveaxis(mask, axis, 0)
        mask = np.moveaxis(np.stack([ndimage.binary_fill_holes(s) for s in moved]), 0, axis)
    return mask


def select_tensor_volumes(grad: GradientTable) -> np.ndarray:
    dw_shells = [s for s in grad.shells() if s["b"] > grad.b0_threshold]
    if not dw_shells:
        raise ValueError("no diffusion-weighted volumes")
    low = [s for s in dw_shells if s["b"] <= DTI_MAX_B] or dw_shells[:1]
    idx = np.flatnonzero(grad.is_b0).tolist()
    for s in low:
        idx += s["indices"]
    return np.array(sorted(idx))


def fit_tensor_v1(data: np.ndarray, grad: GradientTable, mask: np.ndarray):
    """Linear least-squares tensor fit. Returns (v1 world vectors, FA) for masked voxels."""
    g, b = grad.bvecs, grad.bvals
    design = np.column_stack([np.ones_like(b),
                              -b * g[:, 0] ** 2, -b * g[:, 1] ** 2, -b * g[:, 2] ** 2,
                              -2 * b * g[:, 0] * g[:, 1], -2 * b * g[:, 0] * g[:, 2],
                              -2 * b * g[:, 1] * g[:, 2]])
    sig = data[mask].astype(np.float64)  # (M, N)
    floor = np.maximum(sig.max(axis=1, keepdims=True) * 1e-3, 1e-6)
    logs = np.log(np.maximum(sig, floor))
    coef, *_ = np.linalg.lstsq(design, logs.T, rcond=None)  # (7, M)
    dxx, dyy, dzz, dxy, dxz, dyz = coef[1:]
    tensors = np.stack([np.stack([dxx, dxy, dxz], -1),
                        np.stack([dxy, dyy, dyz], -1),
                        np.stack([dxz, dyz, dzz], -1)], -2)
    evals, evecs = np.linalg.eigh(tensors)
    evals = np.clip(evals, 0, None)
    md = evals.mean(axis=1, keepdims=True)
    denom = np.sqrt((evals ** 2).sum(axis=1))
    fa = np.where(denom > 0, np.sqrt(1.5 * ((evals - md) ** 2).sum(axis=1)) / np.where(denom > 0, denom, 1), 0)
    return evecs[:, :, 2], np.clip(fa, 0, 1)


def candidate_transforms(rotation: np.ndarray) -> list[Candidate]:
    flip_fsl = np.diag([-1.0, 1.0, 1.0]) if np.linalg.det(rotation) > 0 else np.eye(3)
    out = []
    for perm in itertools.permutations(range(3)):
        p = np.zeros((3, 3))
        for r, c in enumerate(perm):
            p[r, c] = 1.0
        # flipping all three axes is the same as flipping none (orientations are axial)
        for signs in ((1, 1, 1), (-1, 1, 1), (1, -1, 1), (1, 1, -1)):
            m_vox = np.diag(signs) @ p
            m_fsl = flip_fsl @ m_vox @ flip_fsl
            # M and -M are physically identical (fibre orientations are axial). Report the
            # form whose .bvec-file instruction has the fewest negations.
            if (m_fsl < 0).sum() > 1:
                m_vox, m_fsl = -m_vox, -m_fsl
            out.append(Candidate(matrix_voxel=m_vox,
                                 matrix_world=rotation @ m_vox @ rotation.T,
                                 matrix_fsl=m_fsl))
    return out


def mean_streamline_length(v1_world: np.ndarray, fa: np.ndarray, mask: np.ndarray,
                           affine: np.ndarray, seeds_vox: np.ndarray,
                           step_mm: float) -> float:
    """Deterministic tensor tracking (nearest-neighbour v1), both directions from each seed."""
    shape = np.array(mask.shape)
    to_vox = np.linalg.inv(affine[:3, :3])
    cos_max = np.cos(np.radians(MAX_ANGLE_DEG))
    max_steps = int(MAX_LENGTH_MM / step_mm / 2)

    def lookup(pos):
        idx = np.rint(pos).astype(int)
        inside = np.all((idx >= 0) & (idx < shape), axis=1)
        idx_c = np.clip(idx, 0, shape - 1)
        ii, jj, kk = idx_c.T
        ok = inside & mask[ii, jj, kk] & (fa[ii, jj, kk] >= STOP_FA)
        return ok, v1_world[ii, jj, kk]

    _, d0 = lookup(seeds_vox)
    pos = np.concatenate([seeds_vox, seeds_vox]).astype(float)
    prev = np.concatenate([d0, -d0])
    active = np.ones(len(pos), bool)
    length = np.zeros(len(pos))
    for _ in range(max_steps):
        if not active.any():
            break
        a = np.flatnonzero(active)
        ok, v = lookup(pos[a])
        dots = np.einsum("ij,ij->i", v, prev[a])
        v = np.where(dots[:, None] < 0, -v, v)
        ok &= np.abs(dots) >= cos_max
        active[a[~ok]] = False
        a = a[ok]
        v = v[ok]
        pos[a] += (step_mm * v) @ to_vox.T
        prev[a] = v
        length[a] += step_mm
    n = len(seeds_vox)
    return float((length[:n] + length[n:]).mean())


# --------------------------------------------------------------------------- main entry
def check_gradients(image: DWImage, grad: GradientTable, mask: np.ndarray | None = None,
                    n_seeds: int = 5000, rng_seed: int = 0) -> GradCheckResult:
    vols = select_tensor_volumes(grad)
    data = np.stack([image.get_volume(int(v)) for v in vols], axis=-1)
    sub = GradientTable(grad.bvals[vols], grad.bvecs[vols], b0_threshold=grad.b0_threshold)

    if mask is None:
        # Mean diffusion-weighted image, not b=0: on b=0 the ventricles are the brightest
        # structure, so a histogram threshold separates fluid from tissue instead of
        # brain from background (found on real OpenNeuro data, ds001226).
        mask = brain_mask(data[..., ~sub.is_b0].mean(axis=-1))
    mask = mask.astype(bool) & np.all(np.isfinite(data), axis=-1)
    if mask.sum() < 50:
        raise ValueError("brain mask is too small to check gradients")

    v1_m, fa_m = fit_tensor_v1(data, sub, mask)
    fa = np.zeros(mask.shape, np.float32)
    fa[mask] = fa_m

    seed_pool = np.argwhere(mask & (fa >= SEED_FA))
    if len(seed_pool) < 100:  # low-anisotropy data: take the most anisotropic 10 %
        thr = np.quantile(fa_m, 0.9)
        seed_pool = np.argwhere(mask & (fa >= thr))
    rng = np.random.default_rng(rng_seed)
    pick = rng.choice(len(seed_pool), size=min(n_seeds, len(seed_pool)), replace=False)
    seeds = seed_pool[pick] + rng.uniform(-0.5, 0.5, size=(len(pick), 3))

    step = 0.5 * float(image.voxel_sizes.min())
    candidates = candidate_transforms(image.rotation)
    v1_full = np.zeros(mask.shape + (3,), np.float64)
    for cand in candidates:
        v1_full[mask] = v1_m @ cand.matrix_world.T
        cand.mean_length_mm = mean_streamline_length(v1_full, fa, mask, image.affine, seeds, step)

    current = next(c for c in candidates if c.is_identity)
    ranked = sorted(candidates, key=lambda c: -c.mean_length_mm)
    best = ranked[0]

    if best.mean_length_mm < MIN_USEFUL_LENGTH_MM:
        status = "inconclusive"
        finding = Finding("warning", "gradcheck_inconclusive",
                          f"Gradient check inconclusive: streamlines are short for every axis "
                          f"combination (best {best.mean_length_mm:.1f} mm). The data may have low "
                          "anisotropy, heavy artefacts, or a poor brain mask.")
    elif best.is_identity or best.mean_length_mm < RATIO_FLAG * current.mean_length_mm:
        status = "ok"
        finding = Finding("info", "gradcheck_ok",
                          f"Gradient orientation check passed: the table as given produces the "
                          f"longest streamlines ({current.mean_length_mm:.1f} mm mean).")
    else:
        status = "likely_wrong"
        finding = Finding("warning", "gradcheck_flip",
                          f"Gradient axes look wrong. Changing them ({best.label}) lengthens the "
                          f"mean streamline from {current.mean_length_mm:.1f} to "
                          f"{best.mean_length_mm:.1f} mm. {best.instruction} Re-run with "
                          "--fix-gradients to apply this automatically.")
    return GradCheckResult(status=status, best=best, current=current, candidates=candidates,
                           n_seeds=len(seeds), finding=finding)

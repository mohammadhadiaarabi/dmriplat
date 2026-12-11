"""Rigid and affine registration in world (RAS+ mm) coordinates.

A transform T is a 4×4 world→world matrix taking a point in the *fixed* image's world
space to the corresponding point in the *moving* image's world space; resampling the
moving image onto the fixed grid samples it at T·x. Because every image carries its own
voxel-to-world affine, images of any orientation, resolution or field of view register
without reorientation.

Similarity: normalised mutual information (Studholme et al., Pattern Recognit 1999),
which works across contrasts (b0 ↔ T1) and within them (T1 ↔ template). Coarse-to-fine
with Gaussian smoothing and random voxel sampling; derivative-free optimisation (Powell)
over parameters in mm and degrees.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage
from scipy.optimize import minimize

DEFAULT_LEVELS = ((8.0, 6.0, 20000), (4.0, 3.0, 40000), (2.0, 1.5, 80000))  # (fwhm mm, sample spacing mm, max points)
N_BINS = 32


# ----------------------------------------------------------------------------- transforms
def rotation_matrix(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    rx, ry, rz = np.radians([rx_deg, ry_deg, rz_deg])
    cx, sx, cy, sy, cz, sz = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry), np.cos(rz), np.sin(rz)
    mx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    my = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    mz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return mz @ my @ mx


def params_to_matrix(p: np.ndarray, centre: np.ndarray) -> np.ndarray:
    """p = [tx, ty, tz (mm), rx, ry, rz (deg), sx, sy, sz (log-scale ×100), shxy, shxz, shyz (×100)].

    Rotation, scaling and shear act about ``centre`` (world mm), so translation and
    rotation are nearly independent during optimisation.
    """
    p = np.concatenate([np.asarray(p, float), np.zeros(12 - len(p))])
    lin = rotation_matrix(*p[3:6])
    lin = lin @ np.diag(np.exp(p[6:9] / 100))
    shear = np.eye(3)
    shear[0, 1], shear[0, 2], shear[1, 2] = p[9:12] / 100
    lin = lin @ shear
    m = np.eye(4)
    m[:3, :3] = lin
    m[:3, 3] = centre + p[:3] - lin @ centre
    return m


def matrix_to_params(m: np.ndarray, centre: np.ndarray) -> np.ndarray:
    """Inverse of params_to_matrix for rigid matrices: [tx,ty,tz (mm), rx,ry,rz (deg)]."""
    r = np.asarray(m, float)[:3, :3]
    ry = -np.arcsin(np.clip(r[2, 0], -1, 1))
    rx = np.arctan2(r[2, 1], r[2, 2])
    rz = np.arctan2(r[1, 0], r[0, 0])
    t = m[:3, 3] - centre + r @ centre
    return np.r_[t, np.degrees([rx, ry, rz])]


def resample(moving: np.ndarray, moving_affine: np.ndarray, shape, fixed_affine: np.ndarray,
             transform: np.ndarray | None = None, order: int = 3, cval: float = 0.0) -> np.ndarray:
    """Moving image sampled on the fixed grid (fixed voxel → world → T → moving voxel)."""
    t = np.eye(4) if transform is None else transform
    vox = np.linalg.inv(moving_affine) @ t @ fixed_affine
    return ndimage.affine_transform(np.asarray(moving, float), vox[:3, :3], vox[:3, 3],
                                    output_shape=tuple(shape), order=order, cval=cval,
                                    mode="constant")


def centre_of_mass_world(img: np.ndarray, affine: np.ndarray) -> np.ndarray:
    w = np.clip(np.asarray(img, float), 0, None)
    com = ndimage.center_of_mass(w)
    return (affine @ np.r_[com, 1.0])[:3]


# ----------------------------------------------------------------------------- metric
def nmi(a: np.ndarray, b: np.ndarray, bins: int = N_BINS) -> float:
    """Normalised mutual information (H(A)+H(B))/H(A,B), between 1 and 2."""
    def edges(v):
        lo, hi = np.percentile(v, [0.5, 99.5])
        return np.linspace(lo, hi + 1e-9, bins + 1)
    h, _, _ = np.histogram2d(a, b, bins=[edges(a), edges(b)])
    h = ndimage.gaussian_filter(h, 0.7)  # Parzen-like smoothing: smoother cost surface
    p = h / h.sum()
    px, py = p.sum(1), p.sum(0)
    ent = lambda q: -np.sum(q[q > 0] * np.log(q[q > 0]))  # noqa: E731
    return float((ent(px) + ent(py)) / ent(p))


def correlation_ratio(a: np.ndarray, b: np.ndarray, bins: int = N_BINS) -> float:
    """Fraction of the variance of ``a`` (fixed) explained by binned intensities of ``b``
    (moving), 0–1 (Roche et al., MICCAI 1998; FSL FLIRT's default cross-modal cost).
    Far more sensitive to b0↔T1 misalignment than mutual information in testing."""
    lo, hi = np.percentile(b, [0.5, 99.5])
    idx = np.clip(((b - lo) / max(hi - lo, 1e-12) * bins).astype(int), 0, bins - 1)
    n = np.bincount(idx, minlength=bins).astype(float)
    s1 = np.bincount(idx, weights=a, minlength=bins)
    s2 = np.bincount(idx, weights=a * a, minlength=bins)
    within = np.sum(s2 - np.where(n > 0, s1 ** 2 / np.maximum(n, 1), 0))
    total = np.sum(a * a) - a.sum() ** 2 / len(a)
    return float(1 - within / total) if total > 0 else 0.0


# ----------------------------------------------------------------------------- registration
@dataclass
class Registration:
    matrix: np.ndarray  # fixed world → moving world
    params: np.ndarray
    dof: int
    centre: np.ndarray
    history: list = field(default_factory=list)

    @property
    def translation_mm(self) -> np.ndarray:
        return self.params[:3]

    @property
    def rotation_deg(self) -> np.ndarray:
        return self.params[3:6]


def _quick_score(fixed, fixed_affine, moving, moving_affine, mask, centre, metric):
    """Similarity at a parameter vector, on a coarse smoothed sample (for choosing a start)."""
    vs_f = np.linalg.norm(fixed_affine[:3, :3], axis=0)
    vs_m = np.linalg.norm(moving_affine[:3, :3], axis=0)
    f_s = ndimage.gaussian_filter(fixed, 6 / 2.3548 / vs_f)
    m_s = ndimage.gaussian_filter(moving, 6 / 2.3548 / vs_m)
    pts = np.argwhere(mask)[:: max(1, int(mask.sum() // 20000))]
    world = fixed_affine @ np.c_[pts, np.ones(len(pts))].T
    f_vals = f_s[tuple(pts.T)]
    inv = np.linalg.inv(moving_affine)

    def score(p):
        vox = inv @ params_to_matrix(p, centre) @ world
        return metric(f_vals, ndimage.map_coordinates(m_s, vox[:3], order=1, cval=0.0))
    return score


def register(fixed: np.ndarray, fixed_affine: np.ndarray, moving: np.ndarray,
             moving_affine: np.ndarray, dof: int = 6, fixed_mask: np.ndarray | None = None,
             init: np.ndarray | None = None, levels=DEFAULT_LEVELS, seed: int = 0,
             metric=nmi, ignore_outside: bool = False) -> Registration:
    """Find T (fixed world → moving world) maximising similarity. dof: 6 rigid, 9, or 12 affine.

    ``ignore_outside``: fixed points that map outside the moving image's field of view are left
    out of the similarity instead of being compared with zeros. Needed when the moving image
    crops the anatomy (a T1 with a narrow field of view): otherwise enlarging the fixed image
    until its edges fall outside the crop can score as well as the correct alignment."""
    if dof not in (6, 9, 12):
        raise ValueError("dof must be 6, 9 or 12")
    fixed = np.asarray(fixed, float)
    moving = np.asarray(moving, float)
    vs_f = np.linalg.norm(fixed_affine[:3, :3], axis=0)
    vs_m = np.linalg.norm(moving_affine[:3, :3], axis=0)
    centre = centre_of_mass_world(fixed if fixed_mask is None else fixed * fixed_mask, fixed_affine)
    if fixed_mask is None:
        fixed_mask = fixed > np.percentile(fixed, 50) * 0.3
    if init is not None:
        params = np.asarray(init, float)[:dof].copy()
        if len(params) < dof:
            params = np.r_[params, np.zeros(dof - len(params))]
    else:
        # Start from the scanner coordinates in the headers (exact for images from one
        # session), unless aligning centres of mass scores clearly better (different
        # sessions or scanners). Starting from centres of mass alone failed for b0 → T1.
        params = np.zeros(dof)
        com = np.zeros(dof)
        com[:3] = centre_of_mass_world(moving, moving_affine) - centre
        probe = _quick_score(fixed, fixed_affine, moving, moving_affine, fixed_mask, centre, metric)
        if probe(com) > probe(params) + 0.02 * abs(probe(params)) + 1e-3:
            params = com
    rng = np.random.default_rng(seed)
    moving_aff_inv = np.linalg.inv(moving_affine)
    history = []

    for fwhm, spacing, max_pts in levels:
        f_s = ndimage.gaussian_filter(fixed, fwhm / 2.3548 / vs_f)
        m_s = ndimage.gaussian_filter(moving, fwhm / 2.3548 / vs_m)
        step = np.maximum(np.round(spacing / vs_f).astype(int), 1)
        grid = np.zeros(fixed.shape, bool)
        grid[::step[0], ::step[1], ::step[2]] = True
        pts = np.argwhere(grid & fixed_mask)
        if len(pts) > max_pts:
            pts = pts[rng.choice(len(pts), max_pts, replace=False)]
        pts = pts + rng.uniform(-0.5, 0.5, pts.shape) * (step > 1)  # jitter breaks grid aliasing
        f_vals = ndimage.map_coordinates(f_s, pts.T, order=1)
        world = (fixed_affine @ np.c_[pts, np.ones(len(pts))].T)  # (4, n)
        m_coef = ndimage.spline_filter(m_s, order=3)

        upper = np.array(moving.shape[:3], float)[:, None] - 1

        def cost(p):
            vox = moving_aff_inv @ params_to_matrix(p, centre) @ world
            mv = ndimage.map_coordinates(m_coef, vox[:3], order=3, prefilter=False, mode="constant",
                                         cval=0.0)
            if ignore_outside:
                inside = np.all((vox[:3] >= 0) & (vox[:3] <= upper), axis=0)
                if inside.sum() < 0.25 * len(inside):
                    return 0.0  # (almost) no overlap: worst possible score for every metric used
                return -metric(f_vals[inside], mv[inside])
            return -metric(f_vals, mv)

        scale = np.r_[[2.0] * 3, [2.0] * 3, [2.0] * (dof - 6)]  # initial search steps
        res = minimize(cost, params, method="Powell",
                       options={"xtol": 1e-3, "ftol": 1e-5, "maxfev": 4000,
                                "direc": np.diag(scale)})
        params = res.x
        # "nmi" holds the similarity of whichever metric was used (kept for compatibility)
        history.append({"fwhm_mm": fwhm, "points": int(len(pts)), "nmi": float(-res.fun),
                        "similarity": float(-res.fun), "metric": getattr(metric, "__name__", "custom"),
                        "evaluations": int(res.nfev)})
    return Registration(matrix=params_to_matrix(params, centre), params=params, dof=dof,
                        centre=centre, history=history)

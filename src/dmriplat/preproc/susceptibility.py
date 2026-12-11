"""Susceptibility distortion correction from scans with reversed phase encoding.

Method: Andersson JLR, Skare S, Ashburner J. "How to correct susceptibility distortions
in spin-echo echo-planar images: application to diffusion tensor imaging."
NeuroImage 20:870-888 (2003) - the model behind FSL topup. Written from the paper.

Model. An off-resonance field f(x) (Hz) displaces signal only along the
phase-encoding (PE) voxel axis p, by  u_k(x) = s_k · T_k · f(x)  voxels for scan k,
where s_k = ±1 is the PE polarity and T_k the total readout time (s). Signal is
conserved, so the corrected image is

    C_k(x) = I_k(x + u_k(x) e_p) · (1 + ∂u_k/∂p).

f is found by making all C_k agree (sum of squared differences from their mean),
plus a bending-energy penalty, coarse-to-fine over B-spline grids. Internally the
unknown is g = T_ref · f, the displacement (voxels) of a scan with s = +1 and T = T_ref,
so scans read out in different times can be combined.

Convention: displacement = f × readout time along the PE direction given in voxel axes
(BIDS PhaseEncodingDirection), the same relation topup uses with its acquisition
parameters. Motion between the scans is not modelled (see limitations in the README).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage
from scipy.optimize import minimize

# (smoothing FWHM mm, knot spacing mm, regularisation weight, max iterations) per level
DEFAULT_SCHEDULE = (
    (8.0, 20.0, 1e-1, 60),
    (4.0, 14.0, 3e-2, 60),
    (2.0, 10.0, 1e-2, 60),
    (1.0, 7.0, 3e-3, 60),
    (0.0, 5.0, 1e-3, 80),
)
MIN_JACOBIAN = 0.2  # below this, a barrier term pushes the field back to a folding-free one


# ----------------------------------------------------------------------------- B-splines
def _bspline3(t):
    t = np.abs(t)
    out = np.zeros_like(t)
    a = t < 1
    out[a] = 2 / 3 - t[a] ** 2 + t[a] ** 3 / 2
    b = (t >= 1) & (t < 2)
    out[b] = (2 - t[b]) ** 3 / 6
    return out


def _bspline3_d1(t):
    s = np.sign(t)
    t = np.abs(t)
    out = np.zeros_like(t)
    a = t < 1
    out[a] = -2 * t[a] + 1.5 * t[a] ** 2
    b = (t >= 1) & (t < 2)
    out[b] = -0.5 * (2 - t[b]) ** 2
    return out * s


def _bspline3_d2(t):
    t = np.abs(t)
    out = np.zeros_like(t)
    a = t < 1
    out[a] = -2 + 3 * t[a]
    b = (t >= 1) & (t < 2)
    out[b] = 2 - t[b]
    return out


def basis(n: int, spacing: float, deriv: int = 0) -> np.ndarray:
    """(n, m) cubic B-spline basis along one axis, knots every ``spacing`` voxels,
    centred on the axis and extending past both ends. deriv = derivative order (per voxel)."""
    spacing = float(max(spacing, 1.0))
    m = int(np.ceil((n - 1) / spacing)) + 3
    knots = (n - 1) / 2 + (np.arange(m) - (m - 1) / 2) * spacing
    t = (np.arange(n)[:, None] - knots[None, :]) / spacing
    fn = (_bspline3, _bspline3_d1, _bspline3_d2)[deriv]
    return fn(t) / spacing ** deriv


def apply3(a0, a1, a2, c):
    """Separable tensor product: out[i,j,k] = Σ a0[i,a] a1[j,b] a2[k,c] c[a,b,c]."""
    t = np.tensordot(a0, c, axes=(1, 0))
    t = np.tensordot(t, a1, axes=(1, 1))
    return np.tensordot(t, a2, axes=(1, 1))


class SplineField:
    """Displacement field g (voxels) on a 3D cubic B-spline grid."""

    def __init__(self, shape, spacing_vox, pe_axis, voxel_mm, reg_stride: int = 2):
        self.shape = tuple(shape)
        self.p = pe_axis
        self.b0 = [basis(n, s) for n, s in zip(shape, spacing_vox)]
        self.b1 = [basis(n, s, 1) for n, s in zip(shape, spacing_vox)]
        self.b2 = [basis(n, s, 2) for n, s in zip(shape, spacing_vox)]
        self.ncoef = tuple(b.shape[1] for b in self.b0)
        vs = np.asarray(voxel_mm, float)
        # bending-energy terms on a subsampled grid (second derivatives per mm²)
        self._reg_terms = []
        for i in range(3):
            for j in range(i, 3):
                mats = []
                for ax in range(3):
                    order = (ax == i) + (ax == j)
                    b = (self.b0, self.b1, self.b2)[order][ax][::reg_stride]
                    mats.append(b)
                weight = (1.0 if i == j else 2.0) / (vs[i] * vs[j]) ** 2
                self._reg_terms.append((mats, weight))
        self._reg_n = np.prod([len(m) for m in self._reg_terms[0][0]])

    def _mats(self, deriv_p: bool):
        return [self.b1[a] if (deriv_p and a == self.p) else self.b0[a] for a in range(3)]

    def evaluate(self, c, deriv_p: bool = False):
        return apply3(*self._mats(deriv_p), c)

    def backproject(self, g, deriv_p: bool = False):
        return apply3(*[m.T for m in self._mats(deriv_p)], g)

    def bending(self, c):
        """Bending energy (mean over subsampled voxels) and its gradient w.r.t. c."""
        energy = 0.0
        grad = np.zeros_like(c)
        for mats, w in self._reg_terms:
            d = apply3(*mats, c)
            energy += w * float((d ** 2).sum())
            grad += 2 * w * apply3(*[m.T for m in mats], d)
        return energy / self._reg_n, grad / self._reg_n

    def fit(self, g):
        """Least-squares coefficients reproducing a full-resolution field g."""
        return apply3(*[np.linalg.pinv(b) for b in self.b0], g)


# ----------------------------------------------------------------------------- interpolation
def prefilter_p(img: np.ndarray, p: int) -> np.ndarray:
    """Cubic B-spline coefficients along the PE axis only (shifts happen only along it)."""
    return ndimage.spline_filter1d(np.asarray(img, float), order=3, axis=p, mode="mirror")


def interp_p(coef: np.ndarray, idx: tuple, pos: np.ndarray, p: int, deriv: bool = True):
    """Value (and exact derivative) of the cubic spline along axis p at positions ``pos``,
    for voxels ``idx`` (their other coordinates stay on the grid)."""
    n = coef.shape[p]
    i0 = np.floor(pos).astype(int)
    t = pos - i0
    t2, t3 = t * t, t * t * t
    w = ((1 - t) ** 3 / 6, (3 * t3 - 6 * t2 + 4) / 6, (-3 * t3 + 3 * t2 + 3 * t + 1) / 6, t3 / 6)
    dw = (-(1 - t) ** 2 / 2, 1.5 * t2 - 2 * t, -1.5 * t2 + t + 0.5, t2 / 2)
    val = np.zeros_like(pos)
    dval = np.zeros_like(pos) if deriv else None
    other = list(idx)
    for o, (wo, dwo) in enumerate(zip(w, dw), start=-1):
        other[p] = np.clip(i0 + o, 0, n - 1)
        c = coef[tuple(other)]
        val += wo * c
        if deriv:
            dval += dwo * c
    return val, dval


# ----------------------------------------------------------------------------- estimation
@dataclass
class FieldEstimate:
    displacement: np.ndarray  # g: voxels along +PE axis for polarity +1, readout T_ref
    displacement_dp: np.ndarray  # ∂g/∂p (voxel units), for Jacobian modulation
    pe_axis: int
    t_ref: float | None  # readout time used to convert to Hz (None = unknown)
    history: list = field(default_factory=list)

    @property
    def field_hz(self) -> np.ndarray | None:
        return None if not self.t_ref else self.displacement / self.t_ref


def _smooth(img, fwhm_mm, voxel_mm):
    if fwhm_mm <= 0:
        return img
    sigma = fwhm_mm / 2.3548 / np.asarray(voxel_mm, float)
    return ndimage.gaussian_filter(img, sigma)


def _cost_factory(images, factors, mask, sf: SplineField, lam):
    p = sf.p
    coefs = [prefilter_p(im, p) for im in images]
    idx = np.nonzero(mask)
    base_p = idx[p].astype(float)
    n_vox = float(len(idx[0]))
    shape_c = sf.ncoef
    k = len(images)

    def cost(cflat):
        c = cflat.reshape(shape_c)
        g = sf.evaluate(c)
        gp = sf.evaluate(c, deriv_p=True)
        gm, gpm = g[idx], gp[idx]
        a_vals, d_vals, jac = [], [], []
        for coef, a in zip(coefs, factors):
            val, dval = interp_p(coef, idx, base_p + a * gm, p)
            j = 1 + a * gpm
            a_vals.append(val * j)
            d_vals.append((val, dval))
            jac.append(j)
        mean = sum(a_vals) / k
        data = 0.0
        dg = np.zeros_like(gm)
        dgp = np.zeros_like(gm)
        barrier = 0.0
        for (val, dval), av, j, a in zip(d_vals, a_vals, jac, factors):
            r = av - mean
            data += 0.5 * float((r ** 2).sum())
            dg += r * a * dval * j
            dgp += r * a * val
            short = np.clip(MIN_JACOBIAN - j, 0, None)  # folding barrier
            barrier += 10.0 * float((short ** 2).sum())
            dgp += -20.0 * short * a
        data /= n_vox
        barrier /= n_vox
        dg /= n_vox
        dgp /= n_vox
        full_g = np.zeros(sf.shape)
        full_gp = np.zeros(sf.shape)
        full_g[idx] = dg
        full_gp[idx] = dgp
        grad = sf.backproject(full_g) + sf.backproject(full_gp, deriv_p=True)
        bend, bgrad = sf.bending(c)
        total = data + barrier + lam * bend
        grad = grad + lam * bgrad
        cost.last = {"data": data, "bending": bend, "barrier": barrier}
        return total, grad.ravel()

    cost.last = {}
    return cost


def estimate_field(images, polarities, readout_times, pe_axis: int, voxel_mm,
                   mask: np.ndarray | None = None, schedule=DEFAULT_SCHEDULE,
                   log=None) -> FieldEstimate:
    """Estimate the field from ≥2 b0 images acquired with different PE polarity/readout.

    images: list of 3D arrays on the same voxel grid (already intensity-normalised).
    polarities: list of ±1. readout_times: list of seconds; None = unknown (assumed equal
    to the known ones); 0 = undistorted reference (e.g. a synthetic b0 from a T1).
    """
    if len(images) < 2:
        raise ValueError("need at least two images")
    known = [t for t in readout_times if t is not None and t > 0]
    t_ref = known[0] if known else None
    t_eff = [(t if t is not None else (t_ref or 1.0)) for t in readout_times]
    factors = [s * t / (t_ref or 1.0) for s, t in zip(polarities, t_eff)]
    if np.allclose(factors, factors[0]):
        raise ValueError("all scans have the same phase-encoding polarity and readout time; "
                         "the field cannot be estimated (a reversed phase-encoding scan is needed)")
    shape = images[0].shape
    vs = np.asarray(voxel_mm, float)
    scale = np.median(np.concatenate([im[im > np.percentile(im, 75)] for im in images]))
    imgs = [np.asarray(im, float) / scale for im in images]
    if mask is None:
        mean = sum(imgs) / len(imgs)
        mask = ndimage.binary_dilation(mean > 0.1 * np.percentile(mean, 99), iterations=2)

    g = np.zeros(shape)
    history = []
    for fwhm, spacing_mm, lam, maxiter in schedule:
        sf = SplineField(shape, spacing_mm / vs, pe_axis, vs)
        c0 = sf.fit(g)
        sm = [_smooth(im, fwhm, vs) for im in imgs]
        cost = _cost_factory(sm, factors, mask, sf, lam)
        before = cost(c0.ravel())[0]
        res = minimize(cost, c0.ravel(), jac=True, method="L-BFGS-B",
                       options={"maxiter": maxiter, "maxcor": 20})
        c = res.x.reshape(sf.ncoef)
        g = sf.evaluate(c)
        entry = {"fwhm_mm": fwhm, "knot_spacing_mm": spacing_mm, "lambda": lam,
                 "iterations": int(res.nit), "cost_before": float(before),
                 "cost_after": float(res.fun), **cost.last}
        history.append(entry)
        if log:
            log(entry)
    gp = sf.evaluate(c, deriv_p=True)
    return FieldEstimate(displacement=g, displacement_dp=gp, pe_axis=pe_axis, t_ref=t_ref,
                         history=history)


# ----------------------------------------------------------------------------- application
def unwarp(data: np.ndarray, est: FieldEstimate, polarity: int, readout_time: float | None,
           jacobian: bool = True) -> np.ndarray:
    """Correct a 3D volume or 4D series acquired with the given PE polarity/readout."""
    t_ref = est.t_ref or 1.0
    a = polarity * ((t_ref if readout_time is None else readout_time) / t_ref)
    p = est.pe_axis
    vol4 = data if data.ndim == 4 else data[..., None]
    idx = np.indices(vol4.shape[:3]).reshape(3, -1)
    idx = tuple(idx)
    pos = idx[p] + a * est.displacement.ravel()
    jac = np.clip(1 + a * est.displacement_dp, 0, None) if jacobian else np.ones(vol4.shape[:3])
    out = np.empty(vol4.shape, np.float32)
    for v in range(vol4.shape[3]):
        coef = prefilter_p(vol4[..., v], p)
        val, _ = interp_p(coef, idx, pos, p, deriv=False)
        out[..., v] = val.reshape(vol4.shape[:3]) * jac
    return out if data.ndim == 4 else out[..., 0]

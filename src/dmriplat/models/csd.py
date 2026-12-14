"""Constrained spherical deconvolution: single- and multi-shell, multi-tissue.

Methods, written from the papers:
  Tournier JD, Calamante F, Connelly A. "Robust determination of the fibre orientation
  distribution in diffusion MRI: non-negativity constrained super-resolved spherical
  deconvolution." NeuroImage 35:1459-1472 (2007).
  Jeurissen B, Tournier JD, Dhollander T, Connelly A, Sijbers J. "Multi-tissue constrained
  spherical deconvolution for improved analysis of multi-shell diffusion MRI data."
  NeuroImage 103:411-426 (2014).

Model: every diffusion volume is the sum, over tissues, of the tissue's orientation
distribution convolved with its response function for that volume's shell. White matter
has a full (even, lmax 8) FOD; grey matter and CSF are isotropic (one coefficient each).
The fit is least squares under hard constraints — WM FOD amplitude ≥ 0 on 300 directions
of a hemisphere, GM ≥ 0, CSF ≥ 0 — as in Jeurissen 2014.

Solver: the constrained problem  min ½‖Ax − y‖²  s.t. Hx ≥ 0  is solved exactly through
its dual. With AᵀA = LLᵀ, d = L⁻¹Aᵀy and M = L⁻¹Hᵀ, the multipliers μ solve the
non-negative least-squares problem  min_{μ≥0} ‖Mμ + d‖²  and  x = L⁻ᵀ(d + Mμ).
M is shared by all voxels, so each voxel costs one small NNLS (≈1 ms).
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import cho_factor, solve_triangular
from scipy.optimize import nnls

from .sh import convolution_factors, fibonacci_hemisphere, lm_index, n_coefs, sh_basis, \
    sphere_neighbours

B0_THRESHOLD = 50.0
N_CONSTRAINT_DIRS = 300


# ----------------------------------------------------------------------------- shells
def shell_index(bvals: np.ndarray, b0_threshold: float = B0_THRESHOLD, tol: float = 100.0):
    """Group volumes into shells. Returns (shell b-values ascending, shell number per volume)."""
    b = np.asarray(bvals, float)
    centres: list[float] = []
    for v in np.sort(b):
        v_eff = 0.0 if v <= b0_threshold else v
        if not centres or abs(v_eff - centres[-1]) > tol:
            centres.append(v_eff)
    centres = np.array(centres)
    idx = np.array([int(np.argmin(np.abs(centres - (0.0 if v <= b0_threshold else v)))) for v in b])
    shell_b = np.array([b[idx == s].mean() if centres[s] > 0 else 0.0 for s in range(len(centres))])
    return shell_b, idx


# ----------------------------------------------------------------------------- responses
@dataclass
class Response:
    """Zonal SH coefficients per shell (rows: shells ascending; columns: l = 0, 2, 4, …)."""
    shells: np.ndarray
    coefs: np.ndarray

    @property
    def lmax(self) -> int:
        return 2 * (self.coefs.shape[1] - 1)

    def save(self, path) -> None:
        """MRtrix response-file format (readable by its dwi2fod)."""
        with open(path, "w", encoding="utf-8") as f:
            f.write("# Shells: " + ",".join(f"{b:g}" for b in np.round(self.shells)) + "\n")
            f.write("# written by dmriplat\n")
            for row in self.coefs:
                f.write(" ".join(f"{v:.8g}" for v in row) + "\n")

    @classmethod
    def load(cls, path) -> "Response":
        shells, rows = None, []
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if line.startswith("#"):
                if line.lower().startswith("# shells:"):
                    shells = np.array([float(v) for v in line.split(":", 1)[1].split(",")])
                continue
            if line:
                rows.append([float(v) for v in line.split()])
        width = max(len(r) for r in rows)
        coefs = np.array([r + [0.0] * (width - len(r)) for r in rows])
        if shells is None:
            raise ValueError(f"{path}: no '# Shells:' line; cannot match rows to b-values")
        return cls(shells=shells, coefs=coefs)

    def for_shells(self, shell_b: np.ndarray, tol: float = 100.0) -> np.ndarray:
        """Coefficients matched to the data's shells (error if a shell is missing)."""
        out = np.zeros((len(shell_b), self.coefs.shape[1]))
        for i, b in enumerate(shell_b):
            j = int(np.argmin(np.abs(self.shells - b)))
            if abs(self.shells[j] - b) > tol:
                raise ValueError(f"response has no shell near b={b:g} (has {list(self.shells)})")
            out[i] = self.coefs[j]
        return out


# ----------------------------------------------------------------------------- model
@dataclass
class Layout:
    lmax: int
    tissues: list  # e.g. ["wm", "gm", "csf"]; "wm" (if present) is first and anisotropic
    n_wm: int = field(init=False)

    def __post_init__(self):
        self.n_wm = n_coefs(self.lmax) if "wm" in self.tissues else 0

    @property
    def n_unknowns(self) -> int:
        return self.n_wm + sum(t != "wm" for t in self.tissues)


def forward_matrix(bvals, bvecs, responses: dict, lmax: int) -> tuple[np.ndarray, Layout]:
    """A (n_volumes, n_unknowns): signal = A @ [wm SH coefs, iso tissue coefs]."""
    shell_b, sidx = shell_index(bvals)
    tissues = [t for t in ("wm", "gm", "csf") if t in responses]
    lay = Layout(lmax, tissues)
    g = np.asarray(bvecs, float).copy()
    small = np.linalg.norm(g, axis=1) < 1e-6
    g[small] = [0, 0, 1.0]  # b=0: direction irrelevant (only l=0 response is non-zero)
    cols = []
    if "wm" in tissues:
        h = responses["wm"].for_shells(shell_b)
        ls, _ = lm_index(lmax)
        hl = np.zeros((len(shell_b), len(ls)))
        for c, l in enumerate(ls):
            if l // 2 < h.shape[1]:
                hl[:, c] = h[:, l // 2]
        cols.append(sh_basis(g, lmax) * convolution_factors(lmax) * hl[sidx])
    for t in tissues:
        if t != "wm":
            cols.append(responses[t].for_shells(shell_b)[sidx, :1])
    return np.hstack(cols), lay


def constraint_matrix(lay: Layout, n_dirs: int = N_CONSTRAINT_DIRS) -> np.ndarray:
    blocks = []
    n_iso = lay.n_unknowns - lay.n_wm
    if lay.n_wm:
        h = sh_basis(fibonacci_hemisphere(n_dirs), lay.lmax)
        blocks.append(np.hstack([h, np.zeros((len(h), n_iso))]))
    if n_iso:
        blocks.append(np.hstack([np.zeros((n_iso, lay.n_wm)), np.eye(n_iso)]))
    return np.vstack(blocks)


class CSDSolver:
    """Exact non-negativity-constrained least squares for many voxels sharing one A."""

    def __init__(self, a: np.ndarray, h: np.ndarray, ridge: float = 1e-8):
        q = a.T @ a
        q = q + ridge * np.trace(q) / len(q) * np.eye(len(q))
        self.l = np.linalg.cholesky(q)
        self.m = solve_triangular(self.l, h.T, lower=True)          # L⁻¹Hᵀ
        self.p = solve_triangular(self.l, a.T, lower=True)          # L⁻¹Aᵀ
        self.n_unknowns = a.shape[1]

    def _solve_rows(self, d: np.ndarray) -> np.ndarray:
        z = np.empty_like(d)
        for i, di in enumerate(d):
            mu, _ = nnls(self.m, -di, maxiter=50 * self.m.shape[1])
            z[i] = di + self.m @ mu
        return solve_triangular(self.l.T, z.T, lower=False).T

    def fit(self, y: np.ndarray, workers: int | None = None, chunk: int | None = None) -> np.ndarray:
        """y (n_voxels, n_volumes) → x (n_voxels, n_unknowns). Rows are split into chunks of
        250–2000 voxels so that every worker has several (a few thousand voxels, as in the
        response iterations, used to run on one core)."""
        d = np.asarray(y, float) @ self.p.T
        from ..accel import n_workers
        workers = workers or n_workers()
        if chunk is None:
            chunk = int(np.clip(len(d) // (4 * max(workers, 1)), 250, 2000))
        if workers == 1 or len(d) < 2 * chunk:
            return self._solve_rows(d)
        parts = [d[i:i + chunk] for i in range(0, len(d), chunk)]
        from ..accel import process_pool
        with process_pool(workers) as ex:
            return np.vstack(list(ex.map(self._solve_rows, parts)))


@dataclass
class CSDFit:
    coefs: np.ndarray          # (..., n_unknowns) for voxels in the mask, zeros outside
    layout: Layout
    mask: np.ndarray
    rms: np.ndarray            # residual RMS / mean b0 per voxel

    def wm_fod(self) -> np.ndarray:
        return self.coefs[..., :self.layout.n_wm]

    def tissue(self, name: str) -> np.ndarray:
        """Tissue signal fraction: l=0 coefficient × √(4π) (1 = signal equal to the response)."""
        if name == "wm":
            return self.coefs[..., 0] * np.sqrt(4 * np.pi)
        k = self.layout.n_wm + [t for t in self.layout.tissues if t != "wm"].index(name)
        return self.coefs[..., k] * np.sqrt(4 * np.pi)


def fit_csd(data: np.ndarray, bvals, bvecs, mask: np.ndarray, responses: dict, lmax: int = 8,
            workers: int | None = None) -> CSDFit:
    """Multi-tissue CSD (Jeurissen 2014); with only a "wm" response it is single-tissue CSD."""
    a, lay = forward_matrix(bvals, bvecs, responses, lmax)
    if np.linalg.matrix_rank(a) < a.shape[1]:
        raise ValueError(f"{len(lay.tissues)} tissues with lmax {lmax} are not identifiable from "
                         "these volumes (need at least as many distinct b-values as tissues, "
                         "and enough directions for lmax)")
    solver = CSDSolver(a, constraint_matrix(lay))
    m = mask.astype(bool)
    y = data[m].astype(float)
    x = solver.fit(y, workers=workers)
    coefs = np.zeros(mask.shape + (lay.n_unknowns,), np.float32)
    coefs[m] = x
    shell_b, sidx = shell_index(bvals)
    b0 = y[:, sidx == 0].mean(1) if (sidx == 0).any() and shell_b[0] == 0 else y.mean(1)
    rms = np.zeros(mask.shape, np.float32)
    rms[m] = np.sqrt(np.mean((y - x @ a.T) ** 2, axis=1)) / np.maximum(b0, 1e-6)
    return CSDFit(coefs=coefs, layout=lay, mask=m, rms=rms)


# ----------------------------------------------------------------------------- peaks
_PEAK_DIRS = None


def _peak_grid():
    global _PEAK_DIRS
    if _PEAK_DIRS is None:
        dirs = fibonacci_hemisphere(1500)
        nb = sphere_neighbours(dirs, 7.5)
        k = max(len(n) for n in nb)
        pad = np.array([np.r_[n, np.full(k - len(n), i)] for i, n in enumerate(nb)])
        _PEAK_DIRS = (dirs, pad)
    return _PEAK_DIRS


def _tangent_frame(v):
    a = np.where(np.abs(v[:, :1]) < 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]))
    e1 = np.cross(v, a)
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    return e1, np.cross(v, e1)


def _amp(f, dirs, lmax):
    return np.einsum("nc,nc->n", sh_basis(dirs, lmax), f)


def refine_peaks(f: np.ndarray, v: np.ndarray, lmax: int, steps: int = 6, amp_fn=None) -> tuple[np.ndarray, np.ndarray]:
    """Newton ascent on the sphere (finite-difference gradient/Hessian in the tangent plane).

    ``amp_fn(rows, dirs)`` evaluates each row's function at one direction each; default: SH."""
    amp_fn = amp_fn or (lambda rows, dirs: _amp(rows, dirs, lmax))
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    eps = 0.01
    for _ in range(steps):
        e1, e2 = _tangent_frame(v)
        off = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
        pts = np.stack([v + eps * (a * e1 + b * e2) for a, b in off], 1)
        amps = amp_fn(np.repeat(f, 9, 0), pts.reshape(-1, 3)).reshape(-1, 9)
        g = np.stack([(amps[:, 1] - amps[:, 2]), (amps[:, 3] - amps[:, 4])], 1) / (2 * eps)
        hxx = (amps[:, 1] - 2 * amps[:, 0] + amps[:, 2]) / eps ** 2
        hyy = (amps[:, 3] - 2 * amps[:, 0] + amps[:, 4]) / eps ** 2
        hxy = (amps[:, 5] - amps[:, 6] - amps[:, 7] + amps[:, 8]) / (4 * eps ** 2)
        det = hxx * hyy - hxy ** 2
        ok = (hxx < 0) & (det > 0)
        sx = np.where(ok, -(hyy * g[:, 0] - hxy * g[:, 1]) / np.where(ok, det, 1), 0.02 * g[:, 0])
        sy = np.where(ok, -(-hxy * g[:, 0] + hxx * g[:, 1]) / np.where(ok, det, 1), 0.02 * g[:, 1])
        step = np.stack([sx, sy], 1)
        norm = np.linalg.norm(step, axis=1, keepdims=True)
        step = step * np.minimum(1, 0.05 / np.maximum(norm, 1e-12))  # ≤ 3° per step
        v = v + step[:, :1] * e1 + step[:, 1:] * e2
        v /= np.linalg.norm(v, axis=1, keepdims=True)
    return v, amp_fn(f, v)


def find_peaks(fod: np.ndarray, lmax: int, n_peaks: int = 3, rel_threshold: float = 0.1,
               abs_threshold: float = 0.0, chunk: int = 4000) -> tuple[np.ndarray, np.ndarray]:
    """Local maxima of each FOD (rows of SH coefficients).

    Returns directions (n, n_peaks, 3) and amplitudes (n, n_peaks); missing peaks are NaN.
    Peaks below rel_threshold × the voxel's largest peak, or below abs_threshold, are dropped.
    """
    f = np.asarray(fod, float).reshape(-1, fod.shape[-1])
    dirs, nb = _peak_grid()
    b = sh_basis(dirs, lmax)
    out_v = np.full((len(f), n_peaks, 3), np.nan)
    out_a = np.full((len(f), n_peaks), np.nan)
    for s in range(0, len(f), chunk):
        fc = f[s:s + chunk]
        amp = fc @ b.T
        is_max = (amp >= amp[:, nb].max(-1)) & (amp > 0)
        a_masked = np.where(is_max, amp, -np.inf)
        top = np.argsort(-a_masked, axis=1)[:, :n_peaks]
        valid = np.take_along_axis(a_masked, top, 1) > -np.inf
        rows, cols = np.nonzero(valid)
        if not len(rows):
            continue
        v, a = refine_peaks(fc[rows], dirs[top[rows, cols]], lmax)
        vv = np.full((len(fc), n_peaks, 3), np.nan)
        aa = np.full((len(fc), n_peaks), np.nan)
        vv[rows, cols], aa[rows, cols] = v, a
        # refinement can merge two grid maxima into one peak: drop duplicates (< 5°)
        for p in range(1, n_peaks):
            for q in range(p):
                dup = np.abs(np.einsum("ni,ni->n", vv[:, p], vv[:, q])) > np.cos(np.radians(5))
                aa[dup, p] = np.nan
        order = np.argsort(-np.nan_to_num(aa, nan=-np.inf), axis=1)
        aa = np.take_along_axis(aa, order, 1)
        vv = np.take_along_axis(vv, order[..., None], 1)
        biggest = aa[:, :1]
        drop = (aa < rel_threshold * biggest) | (aa < abs_threshold)
        aa[drop] = np.nan
        vv[drop] = np.nan
        out_v[s:s + chunk], out_a[s:s + chunk] = vv, aa
    shape = fod.shape[:-1]
    return out_v.reshape(shape + (n_peaks, 3)), out_a.reshape(shape + (n_peaks,))

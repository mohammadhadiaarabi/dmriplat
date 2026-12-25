"""Nonlinear registration with FastWarp (Wyss Center, Apache-2.0): symmetric normalisation (SyN).

SyN (Avants et al., Medical Image Analysis 2008;12:26-41) is the deformable registration of
ANTs; FastWarp runs it on the graphics card (Metal, Vulkan, DirectX 12) and, without a usable
one, on the processor (same method, minutes instead of seconds). dmriplat calls the
``fastwarp`` package and keeps the result as a :class:`Warp`.

It replaced dmriplat's own demons registration in 0.35.0. On ds001226 CON01 and CON03 the mean
overlap (Dice) of 12 brain structures with the MNI template was 0.88 and 0.87 with FastWarp, 0.79 and
0.77 with demons, and 0.70 and 0.77 with the affine step alone. Warps saved by earlier versions
can still be read.

Conventions: every matrix and field here maps *fixed* (template) world points to *moving*
(subject) world points, in RAS millimetres; ITK's own files use LPS and are converted.
"""

from __future__ import annotations

import os
import tempfile
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage

LPS = np.diag([-1.0, -1.0, 1.0, 1.0])
MIN_DET, MAX_DET = 0.3, 1.6          # template → subject volume change that an adult or child head can have


@dataclass
class Warp:
    affine_T: np.ndarray       # fixed world → moving world (4×4)
    disp: np.ndarray           # (3, X, Y, Z) world mm, on the fixed grid
    grid_affine: np.ndarray    # fixed grid voxel → world
    history: list
    inv_disp: np.ndarray | None = None   # the inverse field on the same grid (SyN computes both)

    def _field(self, field, pts):
        vox = (pts - self.grid_affine[:3, 3]) @ np.linalg.inv(self.grid_affine[:3, :3]).T
        return np.stack([ndimage.map_coordinates(field[i], vox.T, order=1, mode="nearest")
                         for i in range(3)], 1)

    def map_points(self, pts_fixed_world: np.ndarray) -> np.ndarray:
        """Fixed (template) world points → moving (subject) world points."""
        p = np.asarray(pts_fixed_world, float)
        q = p + self._field(self.disp, p)
        return q @ self.affine_T[:3, :3].T + self.affine_T[:3, 3]

    def inverse_points(self, pts_moving_world: np.ndarray, iterations: int = 12) -> np.ndarray:
        """Moving (subject) world points → fixed (template) world points.

        With the inverse field of SyN: x = z + u⁻¹(z), z = T⁻¹y. Without it (warps saved before
        0.35.0): fixed-point iteration x ← T⁻¹y − u(x)."""
        y = np.asarray(pts_moving_world, float)
        Ti = np.linalg.inv(self.affine_T)
        z = y @ Ti[:3, :3].T + Ti[:3, 3]
        if self.inv_disp is not None:
            return z + self._field(self.inv_disp, z)
        x = z.copy()
        for _ in range(iterations):
            x = z - self._field(self.disp, x)
        return x

    def warp_image(self, moving: np.ndarray, moving_affine: np.ndarray, order: int = 1) -> np.ndarray:
        """Resample a moving image onto the fixed grid through the full mapping."""
        return self.sample(moving, moving_affine, self.disp.shape[1:], self.grid_affine, order)

    def sample(self, moving, moving_affine, shape, affine, order: int = 1, linear_only: bool = False) -> np.ndarray:
        """Resample a moving image onto any template-space grid (``linear_only``: affine step alone)."""
        ijk = np.indices(shape, dtype=float).reshape(3, -1).T
        w = ijk @ affine[:3, :3].T + affine[:3, 3]
        m = w @ self.affine_T[:3, :3].T + self.affine_T[:3, 3] if linear_only else self.map_points(w)
        vox = (m - moving_affine[:3, 3]) @ np.linalg.inv(moving_affine[:3, :3]).T
        return ndimage.map_coordinates(np.asarray(moving, float), vox.T, order=order, cval=0).reshape(shape)

    def folded(self) -> float:
        """Share of grid voxels where the field folds (Jacobian determinant ≤ 0)."""
        J = np.empty(self.disp.shape[1:] + (3, 3), np.float32)
        inv = np.linalg.inv(self.grid_affine[:3, :3])
        for i in range(3):
            J[..., i, :] = np.stack(np.gradient(self.disp[i]), -1) @ inv
            J[..., i, i] += 1
        return float((np.linalg.det(J) <= 0).mean())


def plausible(M: np.ndarray) -> bool:
    """Finite, not mirrored, and a volume change that a head can have."""
    return bool(np.all(np.isfinite(M)) and MIN_DET < float(np.linalg.det(M[:3, :3])) < MAX_DET)


def _itk(img: np.ndarray, affine: np.ndarray):
    """(array, spacing, origin, direction) in ITK's LPS geometry. ITK needs orthogonal axes: an
    image with a sheared header is first resampled onto a straight grid."""
    img = np.nan_to_num(np.asarray(img, np.float32))
    A = np.asarray(affine, float)
    vs = np.sqrt((A[:3, :3] ** 2).sum(0))
    D = A[:3, :3] / vs
    if np.abs(D.T @ D - np.eye(3)).max() > 1e-4:
        c = np.array([[x, y, z] for x in (0, img.shape[0] - 1) for y in (0, img.shape[1] - 1)
                      for z in (0, img.shape[2] - 1)]) @ A[:3, :3].T + A[:3, 3]
        s = float(vs.min())
        B = np.diag([s, s, s, 1.0])
        B[:3, 3] = c.min(0)
        shape = tuple(np.ceil((c.max(0) - c.min(0)) / s).astype(int) + 1)
        M = np.linalg.inv(A) @ B
        img = ndimage.affine_transform(img, M[:3, :3], M[:3, 3], output_shape=shape, order=1)
        A, vs, D = B, np.array([s, s, s]), np.eye(3)
    L = LPS @ A
    return np.ascontiguousarray(img), tuple(map(float, vs)), tuple(map(float, L[:3, 3])), LPS[:3, :3] @ D


def _engine() -> str:
    e = os.environ.get("FASTWARP_ENGINE", "").strip().lower()
    if e:
        return e
    from . import accel
    want = accel._override or os.environ.get("DMRIPLAT_DEVICE", "").strip().lower()
    return "cpu" if want in ("cpu", "torch-cpu") else "auto"          # --device, or "Use the GPU" in the app


def _run(fixed, moving, prefix, iso_mm, log, **kw) -> dict:
    """FastWarp on the graphics card, else on the processor; a coarser grid if memory is short."""
    from .accel import n_workers
    os.environ.setdefault("RAYON_NUM_THREADS", str(n_workers()))     # read at FastWarp's first call
    import fastwarp
    engine, mm, told = _engine(), float(iso_mm), False
    while True:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)         # "auto" announces the CPU this way
                if engine == "auto" and not fastwarp.gpu_available():
                    engine = "cpu"
                if engine == "cpu" and not told:
                    told = True
                    log("  FastWarp runs on the processor (no usable graphics card): this can take several minutes")
                r = fastwarp.register_syn(fixed, moving, prefix, iso_mm=mm, outputs="split", engine=engine, **kw)
            r["iso_mm"] = mm
            return r
        except fastwarp.HostMemoryError:
            if mm >= 2.5:
                raise
            mm = 1.5 if mm < 1.5 else 2.0 if mm < 2 else 2.5
            log(f"  [NOTE] not enough free memory for a finer grid: registering at {mm} mm")
        except BaseException as exc:            # a crash in a graphics driver is not an ordinary Exception
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            if engine == "cpu":
                raise RuntimeError(f"FastWarp could not register the images: {exc}") from exc
            log(f"  [NOTE] the graphics card could not be used ({exc}); FastWarp continues on the processor")
            engine = "cpu"


def register_nonlinear(fixed, fixed_affine, moving, moving_affine, *, spacing: float = 1.0, init=None, log=lambda m: None) -> tuple[Warp, dict]:
    """Rigid, affine (Mattes mutual information) and SyN (cross-correlation) registration.

    ``init``: a 4×4 affine (fixed world → moving world) to start from instead of the centres of
    mass; the affine stage then refines it. Returns the warp and what ran."""
    import nibabel as nib
    kw = {}
    fA = np.asarray(fixed_affine, float)
    if init is not None:
        M = LPS @ np.asarray(init, float) @ LPS
        kw["recipe"] = {"initial": (tuple(np.r_[M[:3, :3].ravel(), M[:3, 3]]), (0.0, 0.0, 0.0)),
                        "stages": [{"transform": "affine"}, {"transform": "syn"}]}
    t0 = time.time()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        pre = str(Path(td) / "w_")
        r = _run(_itk(fixed, fA), _itk(moving, moving_affine), pre, spacing, log, **kw)
        fields = []
        for name in ("1Warp.nii.gz", "1InverseWarp.nii.gz"):
            img = nib.load(pre + name)
            u = np.asarray(img.dataobj, np.float32).reshape(img.shape[:3] + (3,))
            fields.append(np.moveaxis(u * np.array([-1, -1, 1], np.float32), -1, 0))   # LPS → RAS
            grid = np.array(img.affine, float)
            del img
    p, c = np.asarray(r["affine_parameters"], float), np.asarray(r["affine_center"], float)
    M = np.eye(4)
    M[:3, :3] = p[:9].reshape(3, 3)
    M[:3, 3] = p[9:] + c - M[:3, :3] @ c
    warp = Warp(LPS @ M @ LPS, fields[0], grid, [], fields[1])
    info = {"method": "FastWarp SyN", "version": _version(), "engine": r["engine"], "device": r["adapter"],
            "grid_mm": r["iso_mm"], "seconds": round(time.time() - t0, 1)}
    log(f"  FastWarp (rigid, affine, SyN at {r['iso_mm']:g} mm; {r['adapter']}): {info['seconds']:.0f} s")
    return warp, info


def _version() -> str:
    from importlib.metadata import version
    try:
        return version("fastwarp")
    except Exception:
        return "?"

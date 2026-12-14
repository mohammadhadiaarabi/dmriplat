"""Diffusion gradient tables, stored once in RAS+ world coordinates.

FSL bvecs convention (as implemented by MRtrix3, core/dwi/gradient.cpp):
    bvecs are expressed relative to the image's *on-disk voxel axes*, in a
    left-handed frame. If the voxel-to-world rotation has a positive
    determinant (e.g. RAS storage), the first component is negated before
    rotating into world space:

        g_world = R @ F @ g_fsl,   F = diag(-1, 1, 1) if det(R) > 0 else I

MRtrix3 ``.b`` / ``-grad`` tables are already in world coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .image import rotation_from_affine

B0_THRESHOLD = 50.0  # s/mm^2; volumes at or below this count as b=0
SHELL_TOLERANCE = 100.0  # s/mm^2; b-values within this of a shell's first value join it


def _fsl_flip(rotation: np.ndarray) -> np.ndarray:
    return np.diag([-1.0, 1.0, 1.0]) if np.linalg.det(rotation) > 0 else np.eye(3)


def fsl_to_world(bvecs_fsl: np.ndarray, affine: np.ndarray) -> np.ndarray:
    """(N,3) FSL-convention vectors -> (N,3) RAS+ world vectors."""
    rot = rotation_from_affine(affine)
    return (rot @ _fsl_flip(rot) @ np.asarray(bvecs_fsl, float).T).T


def world_to_fsl(bvecs_world: np.ndarray, affine: np.ndarray) -> np.ndarray:
    """(N,3) RAS+ world vectors -> (N,3) FSL-convention vectors for this image."""
    rot = rotation_from_affine(affine)
    return (_fsl_flip(rot) @ rot.T @ np.asarray(bvecs_world, float).T).T


def _read_matrix(path: Path) -> np.ndarray:
    text = Path(path).read_text(encoding="utf-8").replace(",", " ")
    rows = [list(map(float, line.split())) for line in text.splitlines()
            if line.strip() and not line.lstrip().startswith("#")]
    if not rows:
        raise ValueError(f"{Path(path).name} is empty")
    widths = {len(r) for r in rows}
    if len(widths) != 1:
        raise ValueError(f"{Path(path).name}: rows have different numbers of values {sorted(widths)}")
    return np.array(rows, dtype=float)


@dataclass
class GradientTable:
    bvals: np.ndarray  # (N,) s/mm^2
    bvecs: np.ndarray  # (N,3) unit vectors in RAS+ world frame; zero rows for b=0
    source: str = ""
    raw_norms: np.ndarray = field(default=None, repr=False)  # vector lengths before normalising
    b0_threshold: float = B0_THRESHOLD

    def __post_init__(self) -> None:
        self.bvals = np.asarray(self.bvals, float).reshape(-1)
        self.bvecs = np.asarray(self.bvecs, float).reshape(-1, 3)
        if len(self.bvals) != len(self.bvecs):
            raise ValueError(f"{len(self.bvals)} b-values but {len(self.bvecs)} directions")
        if self.raw_norms is None:
            self.raw_norms = np.linalg.norm(self.bvecs, axis=1)
        norms = np.linalg.norm(self.bvecs, axis=1)
        nonzero = norms > 1e-6
        self.bvecs = self.bvecs.copy()
        self.bvecs[nonzero] /= norms[nonzero, None]
        self.bvecs[self.is_b0] = 0.0

    # ---- construction -----------------------------------------------------
    @classmethod
    def from_fsl(cls, bval_path, bvec_path, affine, **kw) -> "GradientTable":
        bvals = _read_matrix(bval_path)
        if 1 not in bvals.shape:
            raise ValueError(f"{Path(bval_path).name} must contain a single row or column")
        bvals = bvals.reshape(-1)
        bvecs = _read_matrix(bvec_path)
        # Standard FSL layout is 3 rows (x, y, z) by N columns; some tools write N x 3.
        # A 3x3 file is ambiguous and is read the standard way (rows = x, y, z).
        if bvecs.shape[0] == 3:
            bvecs = bvecs.T
        elif bvecs.shape[1] != 3:
            raise ValueError(f"{Path(bvec_path).name} must have 3 rows or 3 columns, "
                             f"found shape {bvecs.shape}")
        if len(bvecs) != len(bvals):
            raise ValueError(f"bvecs has {len(bvecs)} directions but bvals has {len(bvals)} values")
        if not (np.all(np.isfinite(bvecs)) and np.all(np.isfinite(bvals))):
            raise ValueError("bvecs/bvals contain NaN or infinite values")
        raw_norms = np.linalg.norm(bvecs, axis=1)
        return cls(bvals, fsl_to_world(bvecs, affine), source="fsl", raw_norms=raw_norms, **kw)

    @classmethod
    def from_mrtrix(cls, path, **kw) -> "GradientTable":
        m = _read_matrix(path)
        if m.shape[1] != 4:
            raise ValueError(f"{Path(path).name}: MRtrix gradient table needs 4 columns (x y z b)")
        return cls(m[:, 3], m[:, :3], source="mrtrix", raw_norms=np.linalg.norm(m[:, :3], axis=1), **kw)

    # ---- queries ----------------------------------------------------------------
    @property
    def n(self) -> int:
        return len(self.bvals)

    @property
    def is_b0(self) -> np.ndarray:
        return self.bvals <= self.b0_threshold

    def shells(self, tolerance: float = SHELL_TOLERANCE) -> list[dict]:
        """Group b-values into shells: [{'b': mean b, 'count': n, 'indices': [...]}, ...]."""
        order = np.argsort(self.bvals, kind="stable")
        groups: list[list[int]] = []
        for idx in order:
            b = self.bvals[idx]
            if self.is_b0[idx]:
                key_b0 = groups and self.is_b0[groups[0][0]]
                if key_b0:
                    groups[0].append(int(idx))
                else:
                    groups.insert(0, [int(idx)])
                continue
            if groups and not self.is_b0[groups[-1][0]] and b - self.bvals[groups[-1][0]] <= tolerance:
                groups[-1].append(int(idx))
            else:
                groups.append([int(idx)])
        return [{"b": float(round(self.bvals[g].mean())), "count": len(g), "indices": sorted(g)}
                for g in groups]

    def transformed(self, matrix: np.ndarray) -> "GradientTable":
        """New table with directions multiplied by a 3x3 matrix (world frame)."""
        return GradientTable(self.bvals.copy(), (np.asarray(matrix) @ self.bvecs.T).T,
                             source=self.source, raw_norms=self.raw_norms.copy(),
                             b0_threshold=self.b0_threshold)

    # ---- export -----------------------------------------------------------------
    def to_fsl(self, affine) -> tuple[np.ndarray, np.ndarray]:
        """(bvals (N,), bvecs (3,N)) in FSL convention for the given image."""
        return self.bvals.copy(), world_to_fsl(self.bvecs, affine).T

    def save_fsl(self, bval_path, bvec_path, affine) -> None:
        bvals, bvecs = self.to_fsl(affine)
        Path(bval_path).write_text(" ".join(_fmt(b, 1) for b in bvals) + "\n", encoding="utf-8")
        Path(bvec_path).write_text(
            "\n".join(" ".join(_fmt(v, 6) for v in row) for row in bvecs) + "\n", encoding="utf-8")

    def save_mrtrix(self, path) -> None:
        lines = [" ".join([_fmt(v, 6) for v in g] + [_fmt(b, 1)])
                 for g, b in zip(self.bvecs, self.bvals)]
        Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _fmt(x: float, decimals: int) -> str:
    s = f"{x:.{decimals}f}"
    return f"{0:.{decimals}f}" if float(s) == 0 else s  # never write "-0.000000"

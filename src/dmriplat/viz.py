"""Slice views of FOD peaks and tissue maps (matplotlib), in world (RAS) orientation."""

from __future__ import annotations

import nibabel as nib
import numpy as np

PLANES = {"sagittal": 0, "coronal": 1, "axial": 2}


def canonical(data: np.ndarray, affine: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reorder/flip voxel axes to the closest RAS orientation (no resampling)."""
    arr = np.asarray(data)
    is_bool = arr.dtype == bool
    img = nib.Nifti1Image(arr.astype(np.uint8) if is_bool else arr, affine)
    c = nib.as_closest_canonical(img)
    out = np.asarray(c.dataobj)
    return (out > 0 if is_bool else out), c.affine


def peak_segments(peaks: np.ndarray, plane: str, index: int, box=None, scale: float = 0.9):
    """2D line segments for peaks (canonical voxel grid, world-frame vectors × amplitude).

    Returns segments (n, 2, 2) in (column, row) display coordinates and RGB colours by
    |x|,|y|,|z| of the 3D direction (red left-right, green front-back, blue up-down)."""
    ax = PLANES[plane]
    keep = [i for i in range(3) if i != ax]
    sl = [slice(None)] * 3
    sl[ax] = index
    p = peaks[tuple(sl)]  # (n1, n2, 3k)
    n1, n2 = p.shape[:2]
    k = p.shape[-1] // 3
    p = p.reshape(n1, n2, k, 3)
    amp = np.linalg.norm(p, axis=-1)
    norm = np.nanmax(amp) if np.isfinite(amp).any() else 1.0
    segs, cols = [], []
    r0, r1, c0, c1 = box if box else (0, n1, 0, n2)
    for i in range(r0, r1):
        for j in range(c0, c1):
            for q in range(k):
                v = p[i, j, q]
                if not np.all(np.isfinite(v)) or amp[i, j, q] <= 0:
                    continue
                u = v / amp[i, j, q]
                half = 0.5 * scale * np.sqrt(amp[i, j, q] / norm)  # sqrt keeps small peaks visible
                d = np.array([u[keep[0]], u[keep[1]]]) * half
                segs.append([[i - d[0], j - d[1]], [i + d[0], j + d[1]]])
                cols.append(np.abs(u))
    return np.array(segs).reshape(-1, 2, 2), np.array(cols).reshape(-1, 3)


def show_peaks(ax, background: np.ndarray, peaks: np.ndarray, affine: np.ndarray, plane: str,
               index: int | None = None, box=None, title: str = "", cmap="gray", rgb=False, lw=1.0):
    """Background slice with peak sticks. Inputs in stored orientation; reoriented to RAS here."""
    from matplotlib.collections import LineCollection
    bg, _ = canonical(background, affine)
    pk, _ = canonical(peaks, affine)
    a = PLANES[plane]
    index = bg.shape[a] // 2 if index is None else index
    sl = [slice(None)] * 3
    sl[a] = index
    img = bg[tuple(sl)]
    ax.imshow(np.transpose(img, (1, 0, 2)) if rgb else img.T, origin="lower", cmap=None if rgb else cmap,
              interpolation="nearest")
    segs, cols = peak_segments(pk, plane, index, box)
    ax.add_collection(LineCollection(segs, colors=np.clip(cols, 0, 1), linewidths=lw, rasterized=True))
    if box:
        ax.set_xlim(box[0] - 0.5, box[1] - 0.5)
        ax.set_ylim(box[2] - 0.5, box[3] - 0.5)
    ax.set_title(title, fontsize=8)
    ax.axis("off")
    return index


def show_streamlines(ax, streamlines, view: str = "axial", n_max: int = 6000, slab=None, seed: int = 0,
                     lw: float = 0.25, alpha: float = 0.5, title: str = ""):
    """Project streamlines (world mm) onto a plane, coloured by local direction (|x|,|y|,|z|).
    ``slab`` = (axis_value_min, axis_value_max) keeps only segments within a slab (mm)."""
    from matplotlib.collections import LineCollection
    ax_idx = {"sagittal": 0, "coronal": 1, "axial": 2}[view]
    keep = [i for i in range(3) if i != ax_idx]
    rng = np.random.default_rng(seed)
    sel = rng.permutation(len(streamlines))[:n_max]
    segs, cols = [], []
    for i in sel:
        s = np.asarray(streamlines[i])
        if len(s) < 2:
            continue
        a, b = s[:-1], s[1:]
        if slab is not None:
            mid = 0.5 * (a[:, ax_idx] + b[:, ax_idx])
            k = (mid >= slab[0]) & (mid <= slab[1])
            a, b = a[k], b[k]
            if not len(a):
                continue
        d = b - a
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        segs.append(np.stack([a[:, keep], b[:, keep]], 1))
        cols.append(np.abs(d))
    if segs:
        segs = np.concatenate(segs)
        cols = np.concatenate(cols)
        ax.add_collection(LineCollection(segs, colors=np.c_[cols, np.full(len(cols), alpha)], linewidths=lw,
                                         rasterized=True))
        lo, hi = segs.reshape(-1, 2).min(0), segs.reshape(-1, 2).max(0)
        ax.set_xlim(lo[0] - 2, hi[0] + 2)
        ax.set_ylim(lo[1] - 2, hi[1] + 2)
    ax.set_facecolor("black")
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=8)

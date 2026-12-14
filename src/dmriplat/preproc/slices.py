"""Odd/even slice intensity differences (interleaved 2D acquisitions).

In interleaved multi-slice EPI, the slices acquired in the second pass can differ in signal from
those of the first (slice cross-talk: imperfect slice profiles partly saturate the neighbouring
slices excited shortly before). The result is an alternating bright/dark pattern from slice to
slice, visible as stripes in sagittal and coronal views. When the size of the pattern differs
between b-values it does not cancel in the diffusion fit and biases the maps (AOMIC-PIOP2 sub-0001,
Philips: odd slices 3.7% darker in the b=0 and 6.2% in the b=1000 volumes, making MD 3.5% higher
and FA 1.4% lower in odd slices).

Correction, per volume: the logarithm of the robust mean brain signal of each slice is modelled
as a smooth trend along the slice axis plus one offset for odd slices,
``log s(z) = Σ c_k z^k + δ · [z odd]``, fitted by least squares (anatomy varies smoothly with z,
it does not alternate with slice parity). Odd slices are then multiplied by exp(−δ/2) and even
slices by exp(+δ/2), which removes the alternation without changing the overall level. It runs
before eddy-current/motion correction, while slices are still in the acquired geometry.
"""

from __future__ import annotations

import numpy as np

DETECT_PERCENT = 1.0      # apply in "auto" mode when the median |δ| over volumes exceeds this


def slice_axis(meta: dict | None, ndim: int = 3) -> int:
    d = (meta or {}).get("SliceEncodingDirection", "k")
    return {"i": 0, "j": 1, "k": 2}.get(str(d).rstrip("-"), 2)


def _slice_means(d, m, zs):
    """log trimmed-mean signal per slice and volume: (len(zs), n_volumes)."""
    out = np.full((len(zs), d.shape[3]), np.nan)
    for a, z in enumerate(zs):
        sl = d[:, :, z, :][m[:, :, z]]                    # (voxels, volumes)
        for v in range(d.shape[3]):
            vals = sl[:, v]
            vals = vals[vals > 0]
            if len(vals) < 20:
                continue
            lo, hi = np.percentile(vals, [10, 90])
            sel = vals[(vals >= lo) & (vals <= hi)]
            out[a, v] = np.log(sel.mean()) if len(sel) else np.nan
    return out


def parity_model(data: np.ndarray, mask: np.ndarray, axis: int = 2, degree: int = 6, parity_degree: int = 4,
                 min_voxels: int = 100) -> np.ndarray:
    """Odd/even offset δ (log scale, odd relative to even) for every slice and volume:
    (n_slices, n_volumes). Per volume, log s(z) = Σ_k c_k z^k + [z odd]·Σ_j a_j z^j is fitted by
    least squares: a smooth anatomical trend plus an offset that may itself vary smoothly along
    the slice axis (AOMIC-PIOP2: odd slices 18% darker at the bottom of the head at b=1000, 4% in
    the upper middle and 6% at the top). A quartic offset keeps every 8-slice slab within ±0.9%
    there; a quadratic one left 1.8% at the top. Slices outside the fitted range keep the
    nearest fitted value."""
    d = np.moveaxis(np.asarray(data, np.float32), axis, 2)
    m = np.moveaxis(np.asarray(mask, bool), axis, 2)
    nz, nv = d.shape[2], d.shape[3]
    zs = np.flatnonzero([m[:, :, z].sum() >= min_voxels for z in range(nz)])
    out = np.full((nz, nv), np.nan)
    if len(zs) < degree + parity_degree + 6:
        return out
    c, s = zs.mean(), max(zs.std(), 1)
    x = (zs - c) / s
    odd = (zs % 2 == 1).astype(float)
    X = np.column_stack([x ** k for k in range(degree + 1)] + [odd * x ** j for j in range(parity_degree + 1)])
    Y = _slice_means(d, m, zs)
    xall = (np.clip(np.arange(nz), zs.min(), zs.max()) - c) / s
    P = np.column_stack([xall ** j for j in range(parity_degree + 1)])
    for v in range(nv):
        ok = np.isfinite(Y[:, v])
        if ok.sum() < X.shape[1] + 3:
            continue
        coef, *_ = np.linalg.lstsq(X[ok], Y[ok, v], rcond=None)
        out[:, v] = P @ coef[degree + 1:]
    return out


def parity_offsets(data: np.ndarray, mask: np.ndarray, axis: int = 2, degree: int = 6,
                   min_voxels: int = 100) -> np.ndarray:
    """One δ per volume (the z-average of the parity model), for reporting."""
    return np.nanmean(parity_model(data, mask, axis, degree, 0, min_voxels), axis=0)


def correct(data: np.ndarray, delta: np.ndarray, axis: int = 2) -> np.ndarray:
    """Remove the odd/even offsets: odd slices × exp(−δ/2), even slices × exp(+δ/2). ``delta`` is
    either one value per volume or (n_slices, n_volumes)."""
    out = np.asarray(data, np.float32).copy()
    o = np.moveaxis(out, axis, 2)                       # view
    dl = np.nan_to_num(np.asarray(delta, float))
    if dl.ndim == 1:
        dl = np.broadcast_to(dl, (o.shape[2], o.shape[3]))
    sign = np.where(np.arange(o.shape[2]) % 2 == 1, -0.5, 0.5)[:, None]
    o *= np.exp(sign * dl)[None, None].astype(np.float32)
    return out


def head_mask(b0: np.ndarray) -> np.ndarray:
    """Head signal (brain and the inferior slices a brain mask leaves out): above a quarter of the
    98th percentile, opened."""
    from scipy import ndimage
    thr = 0.25 * np.percentile(b0[b0 > 0], 98) if (b0 > 0).any() else 0
    return ndimage.binary_opening(b0 > thr, iterations=2)


def run(in_path, out_path, bval_path=None, sidecar=None, mode: str = "auto", log=print) -> dict:
    """Estimate (and in "auto" mode when detected, or "on") correct odd/even slice offsets."""
    import json
    from pathlib import Path

    import nibabel as nib

    img = nib.load(str(in_path))
    data = np.asarray(img.dataobj, np.float32)
    meta = json.loads(Path(sidecar).read_text(encoding="utf-8")) if sidecar and Path(sidecar).exists() else {}
    ax = slice_axis(meta)
    bv = np.loadtxt(str(bval_path)) if bval_path else np.zeros(data.shape[3])
    b0 = data[..., bv < 50].mean(-1) if (bv < 50).any() else data.mean(-1)
    mask = head_mask(b0)
    model = parity_model(data, mask, ax)               # (slices, volumes)
    delta = np.nanmean(model, axis=0)
    pct = 100 * (np.exp(delta) - 1)
    shells = {}
    for b in np.unique(np.round(bv / 100) * 100):
        sel = np.round(bv / 100) * 100 == b
        shells[str(int(b))] = round(float(np.nanmedian(pct[sel])), 2)
    med = float(np.nanmedian(np.abs(pct))) if np.isfinite(pct).any() else 0.0
    apply = mode == "on" or (mode == "auto" and med > DETECT_PERCENT)
    rep = {"slice_axis": "ijk"[ax], "odd_minus_even_percent_by_shell": shells,
           "median_abs_percent": round(med, 2), "applied": bool(apply), "mode": mode,
           "per_volume_percent": [None if not np.isfinite(p) else round(float(p), 2) for p in pct]}
    nz = model.shape[0]
    thirds = [(0, nz // 3), (nz // 3, 2 * nz // 3), (2 * nz // 3, nz)]
    rep["by_third_percent"] = [round(float(100 * (np.exp(np.nanmedian(model[a:b])) - 1)), 2) for a, b in thirds]
    if apply:
        out = correct(data, model, ax)
        after = parity_model(out, mask, ax)
        rep["median_abs_percent_after"] = round(float(np.nanmedian(np.abs(100 * (np.exp(after) - 1)))), 2)
        nib.save(nib.Nifti1Image(out, img.affine, img.header), str(out_path))
        log(f"  odd/even slice intensity: odd slices {', '.join(f'b={k}: {v:+.1f}%' for k, v in shells.items())} "
            f"relative to even → corrected (now {rep['median_abs_percent_after']:.2f}%)")
    else:
        log(f"  odd/even slice intensity: {med:.2f}% (below {DETECT_PERCENT}%), not corrected")
    return rep

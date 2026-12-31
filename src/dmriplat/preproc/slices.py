"""Odd/even slice intensity differences (interleaved 2D acquisitions).

In interleaved multi-slice EPI, the slices acquired in the second pass can differ in signal from
those of the first (slice cross-talk: imperfect slice profiles partly saturate the neighbouring
slices excited shortly before). The result is an alternating bright/dark pattern from slice to
slice, visible as stripes in sagittal and coronal views. When the size of the pattern differs
between b-values it does not cancel in the diffusion fit and biases the maps (AOMIC-PIOP2 sub-0001,
Philips: odd slices 3.7% darker in the b=0 and 6.2% in the b=1000 volumes, making MD 3.5% higher
and FA 1.4% lower in odd slices).

Correction, per shell: the logarithm of the robust mean brain signal of each slice, taken as the
median over the volumes of the shell, is modelled as a smooth trend along the slice axis plus an
offset for odd slices, ``log s(z) = Σ c_k z^k + δ(z) · [z odd]``, fitted by least squares (anatomy
varies smoothly with z, it does not alternate with slice parity). Odd slices are then multiplied by
exp(−δ/2) and even slices by exp(+δ/2), which removes the alternation without changing the overall
level. It runs before eddy-current/motion correction, while slices are still in the acquired geometry.

The pattern belongs to the sequence, so it is the same in every volume of a shell. Up to 0.42 it was
fitted volume by volume: a volume with signal dropout in every second slice (sudden motion) then gave
a false pattern, and intact slices were scaled by up to a factor of two (ds001226 sub-CON01, volume
65). The median over volumes ignores such volumes. A shell is corrected only when the offset exceeds
the threshold and keeps one sign along the head; an offset that changes sign is fitted anatomy.
"""

from __future__ import annotations

import numpy as np

DETECT_PERCENT = 1.0      # apply in "auto" mode when |δ| of a shell exceeds this
SAME_SIGN = 0.8           # ... and at least this share of the slices has the sign of the mean offset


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


def _fit(y, zs, nz, degree, parity_degree):
    """Odd-slice offset δ(z) for all nz slices from one log slice profile, or None."""
    c, s = zs.mean(), max(zs.std(), 1)
    x = (zs - c) / s
    odd = (zs % 2 == 1).astype(float)
    X = np.column_stack([x ** k for k in range(degree + 1)] + [odd * x ** j for j in range(parity_degree + 1)])
    ok = np.isfinite(y)
    if ok.sum() < X.shape[1] + 3:
        return None
    coef, *_ = np.linalg.lstsq(X[ok], y[ok], rcond=None)
    xall = (np.clip(np.arange(nz), zs.min(), zs.max()) - c) / s
    return np.column_stack([xall ** j for j in range(parity_degree + 1)]) @ coef[degree + 1:]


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
    Y = _slice_means(d, m, zs)
    for v in range(nv):
        f = _fit(Y[:, v], zs, nz, degree, parity_degree)
        if f is not None:
            out[:, v] = f
    return out


def shell_model(data: np.ndarray, mask: np.ndarray, shell: np.ndarray, axis: int = 2, min_voxels: int = 100):
    """Odd/even offset of each shell from the median slice profile of its volumes. Returns
    (offsets (n_slices, n_volumes), {shell: {"mean": δ, "same_sign": share of slices}})."""
    d = np.moveaxis(np.asarray(data, np.float32), axis, 2)
    m = np.moveaxis(np.asarray(mask, bool), axis, 2)
    nz = d.shape[2]
    zs = np.flatnonzero([m[:, :, z].sum() >= min_voxels for z in range(nz)])
    out, info = np.full((nz, d.shape[3]), np.nan), {}
    if len(zs) < 16:
        return out, info
    Y = _slice_means(d, m, zs)
    Y = Y - np.nanmedian(Y, axis=0)
    for b in np.unique(shell):
        sel = shell == b
        y = np.nanmedian(Y[:, sel], axis=1)
        dz, d0 = _fit(y, zs, nz, 6, 4), _fit(y, zs, nz, 6, 0)
        if dz is None or d0 is None:
            continue
        out[:, sel] = dz[:, None]
        mean = float(d0[0])
        info[b] = {"mean": mean, "same_sign": float(np.mean(np.sign(dz[zs]) == np.sign(mean)))}
    return out, info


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
    shell = np.round(bv / 100) * 100
    model, info = shell_model(data, mask, shell, ax)   # (slices, volumes)
    pc = lambda x: 100 * (np.exp(x) - 1)               # noqa: E731
    shells = {str(int(b)): round(float(pc(i["mean"])), 2) for b, i in info.items()}
    found = [b for b, i in info.items() if abs(pc(i["mean"])) > DETECT_PERCENT and i["same_sign"] >= SAME_SIGN]
    use = list(info) if mode == "on" else found if mode == "auto" else []
    apply = bool(use)
    med = max((abs(pc(info[b]["mean"])) for b in (use or info)), default=0.0)
    rep = {"slice_axis": "ijk"[ax], "odd_minus_even_percent_by_shell": shells,
           "same_sign_share_by_shell": {str(int(b)): round(i["same_sign"], 2) for b, i in info.items()},
           "median_abs_percent": round(float(med), 2), "applied": apply, "mode": mode,
           "shells_corrected": [int(b) for b in use]}
    model[:, ~np.isin(shell, use)] = 0
    nz = model.shape[0]
    thirds = [(0, nz // 3), (nz // 3, 2 * nz // 3), (2 * nz // 3, nz)]
    rep["by_third_percent"] = [round(float(pc(np.nanmedian(model[a:b]))), 2) for a, b in thirds]
    if apply:
        out = correct(data, model, ax)
        _, after = shell_model(out, mask, shell, ax)
        rep["median_abs_percent_after"] = round(float(max(abs(pc(after[b]["mean"])) for b in use)), 2)
        nib.save(nib.Nifti1Image(out, img.affine, img.header), str(out_path))
        log(f"  odd/even slice intensity: odd slices {', '.join(f'b={k}: {v:+.1f}%' for k, v in shells.items())} "
            f"relative to even → corrected (now {rep['median_abs_percent_after']:.2f}%)")
    else:
        log(f"  odd/even slice intensity: {med:.2f}%, no constant odd/even pattern, not corrected")
    return rep

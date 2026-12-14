"""Susceptibility correction from a B0 field map (BIDS fmap: phasediff, phase1/phase2, fieldmap).

A gradient-echo field map measures the off-resonance field directly, so it is the preferred
correction when there is no reverse phase-encoded scan (the T1/Synb0 route is experimental).
Supported BIDS cases:

1. ``*_phasediff`` (+ ``magnitude1``), with EchoTime1/EchoTime2 in the sidecar;
2. ``*_phase1`` / ``*_phase2`` (+ magnitudes), each with its EchoTime;
3. ``*_fieldmap`` (+ ``magnitude``) with Units Hz, rad/s or T.

Units are detected from the values: radians (±π), Philips maps already in Hz that wrap at
±1/(2ΔTE) (AOMIC: ±100 Hz for ΔTE 5 ms), or vendor integer scales (Siemens ±4096). Wrapped phase
is unwrapped with the Laplacian method (Schofield & Zhu, Opt Lett 2003) followed by a
whole-cycle correction, smoothed in the brain and extended smoothly outside it.

The map is rigidly registered to the b0 through its magnitude image (undistorted, so it is also
the reference for checking the result). The sign relating the measured field to the voxel shift
depends on the vendor's phase convention, so both signs are applied to the b0 and the one that
matches the magnitude image better is kept; the result says whether that agrees with the
sidecar's phase-encoding sign.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.fft import dctn, idctn

GAMMA_HZ_PER_T = 42.576e6


# ----------------------------------------------------------------------------- reading
def _sidecar(p: Path) -> dict:
    j = Path(str(p).replace(".nii.gz", ".json").replace(".nii", ".json"))
    return json.loads(j.read_text(encoding="utf-8")) if j.exists() else {}


def find_fieldmap(dwi: Path) -> dict | None:
    """BIDS fmap/ files next to the DWI folder: {"kind", "files", "magnitude"} or None."""
    fmap = Path(dwi).parent.parent / "fmap"
    if not fmap.is_dir():
        return None
    ses = re.search(r"(ses-[A-Za-z0-9]+)", Path(dwi).name)
    pick = lambda pat: sorted(f for f in fmap.glob(pat) if not ses or ses.group(1) in f.name)  # noqa: E731
    pd, p1, p2, fm = pick("*_phasediff.nii*"), pick("*_phase1.nii*"), pick("*_phase2.nii*"), pick("*_fieldmap.nii*")
    mag = pick("*_magnitude1.nii*") or pick("*_magnitude.nii*")
    if pd:
        return {"kind": "phasediff", "files": [pd[0]], "magnitude": mag[0] if mag else None}
    if p1 and p2:
        return {"kind": "phase", "files": [p1[0], p2[0]], "magnitude": mag[0] if mag else None}
    if fm:
        return {"kind": "fieldmap", "files": [fm[0]], "magnitude": mag[0] if mag else None}
    return None


def _to_radians(x: np.ndarray, dte: float | None) -> tuple[np.ndarray, str]:
    lo, hi = float(np.nanmin(x)), float(np.nanmax(x))
    r = max(abs(lo), abs(hi))
    if r <= np.pi + 0.05:
        return x, "radians"
    if dte and abs(r - 1 / (2 * dte)) < 0.05 / (2 * dte):
        return x * 2 * np.pi * dte, "Hz, wrapped at ±1/(2ΔTE) (Philips)"
    return (x - lo) / max(hi - lo, 1e-9) * 2 * np.pi - np.pi, f"integer scale [{lo:g}, {hi:g}] → [−π, π)"


def unwrap_laplacian(phi: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Phase unwrapping by the Laplacian method plus a whole-cycle correction: the smooth
    Laplacian estimate decides which multiple of 2π to add to each wrapped value."""
    def lap(f):
        return sum(np.gradient(np.gradient(f, axis=a), axis=a) for a in range(f.ndim))

    def inv_lap(f):
        F = dctn(f, norm="ortho")
        k = np.meshgrid(*[np.pi * np.arange(n) / n for n in f.shape], indexing="ij")
        den = sum(2 * np.cos(kk) - 2 for kk in k)
        den.flat[0] = 1
        F /= den
        F.flat[0] = 0
        return idctn(F, norm="ortho")
    s, c = np.sin(phi), np.cos(phi)
    est = inv_lap(c * lap(s) - s * lap(c))
    k = np.round((est - phi) / (2 * np.pi))
    k = ndimage.median_filter(k, 3)                     # isolated cycle errors
    out = _fix_cycle_regions(phi + 2 * np.pi * k, phi, mask)
    # whole-field offset: the brain median should be the multiple of 2π closest to zero
    med = float(np.median(out[mask])) if mask.any() else 0.0
    return out - 2 * np.pi * np.round(med / (2 * np.pi))


def unwrap_quality_guided(phi: np.ndarray, mask: np.ndarray, magnitude: np.ndarray | None = None) -> np.ndarray:
    """3D quality-guided phase unwrapping (after Herráez et al., Appl Opt 2002;41:7437, and its
    3D form, Abdul-Rahman et al., Appl Opt 2007;46:6623): each voxel's reliability is the inverse
    of its wrapped second differences (smooth phase = reliable), optionally times the magnitude;
    unwrapping starts at the most reliable voxel and grows through the mask, always adding the
    most reliable voxel next to the unwrapped region, unwrapped against the mean of its already
    unwrapped neighbours. Errors therefore stay in unreliable voxels at the end of the path
    instead of forming wrongly unwrapped patches inside smooth tissue (as the Laplacian method
    did in the orbitofrontal lobe of AOMIC-PIOP2 sub-0001: neighbours 200 Hz apart)."""
    import heapq
    wrap = lambda x: (x + np.pi) % (2 * np.pi) - np.pi          # noqa: E731
    # pad by one voxel (outside the mask) so neighbours are plain flat-index offsets
    P = np.pad(np.asarray(phi, float), 1)
    M = np.pad(np.asarray(mask, bool), 1)
    d2 = np.zeros(P.shape)
    for a in range(3):
        f, b_ = np.roll(P, 1, a), np.roll(P, -1, a)
        d2 += (wrap(f - P) - wrap(P - b_)) ** 2                  # Herráez second difference
    rel = 1.0 / (1e-6 + d2)
    if magnitude is not None and mask.any():
        m = np.pad(np.asarray(magnitude, float), 1)
        rel *= (m / max(np.percentile(m[M], 95), 1e-9)).clip(0.05, 1)
    shape = P.shape
    offs = (shape[1] * shape[2], -shape[1] * shape[2], shape[2], -shape[2], 1, -1)
    fp, fr, fm = P.ravel(), rel.ravel(), M.ravel()
    out = np.zeros(fp.size)
    done = np.zeros(fp.size, bool)
    lab, n = ndimage.label(M)
    flab = lab.ravel()
    two_pi = 2 * np.pi
    for comp in range(1, n + 1):
        idx = np.flatnonzero(flab == comp)
        seed = int(idx[np.argmax(fr[idx])])
        out[seed] = fp[seed]
        done[seed] = True
        heap = [(-fr[seed + o], seed + o) for o in offs if fm[seed + o]]
        heapq.heapify(heap)
        while heap:
            _, v = heapq.heappop(heap)
            if done[v]:
                continue
            s_, c_ = 0.0, 0
            for o in offs:
                w = v + o
                if done[w]:
                    s_ += out[w]
                    c_ += 1
            ref = s_ / c_
            out[v] = fp[v] + two_pi * round((ref - fp[v]) / two_pi)
            done[v] = True
            for o in offs:
                w = v + o
                if fm[w] and not done[w]:
                    heapq.heappush(heap, (-fr[w], w))
    return out.reshape(shape)[1:-1, 1:-1, 1:-1]


def _fix_cycle_regions(out: np.ndarray, phi: np.ndarray, mask: np.ndarray, rounds: int = 6) -> np.ndarray:
    """Where the phase is steep (a strong sinus lobe) the Laplacian estimate falls short and a
    whole region gets one cycle too few or too many. A true field is continuous, so each region
    of constant cycle count is compared with the voxels just outside it: a jump of about 2π at its
    border means the region is off by that many cycles."""
    out = out.copy()
    big = mask.sum()
    for _ in range(rounds):
        changed = False
        k = np.round((out - phi) / (2 * np.pi)).astype(int)
        for kv in np.unique(k[mask]):
            lab, n = ndimage.label((k == kv) & mask)
            if n == 0:
                continue
            sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
            for r in np.argsort(sizes):                  # small regions first
                if sizes[r] > 0.5 * big:
                    continue
                reg = lab == r + 1
                ring = ndimage.binary_dilation(reg) & ~reg & mask
                if not ring.any():
                    continue
                edge = reg & ndimage.binary_dilation(ring)
                jump = float(np.median(out[ring]) - np.median(out[edge]))
                if abs(jump) > np.pi:
                    out[reg] += 2 * np.pi * np.round(jump / (2 * np.pi))
                    changed = True
        if not changed:
            break
    return out


def _fill_and_smooth(f: np.ndarray, mask: np.ndarray, voxel_mm, fwhm_mm=4.0) -> np.ndarray:
    """Smooth inside the mask (normalised convolution) and extend outside by nearest values,
    then smooth: no edge artefacts when the field is resampled or differentiated."""
    sig = fwhm_mm / 2.3548 / np.asarray(voxel_mm, float)
    w = ndimage.gaussian_filter(mask.astype(float), sig)
    sm = ndimage.gaussian_filter(np.where(mask, f, 0.0), sig) / np.maximum(w, 1e-6)
    inside = w > 0.2
    idx = ndimage.distance_transform_edt(~inside, return_distances=False, return_indices=True)
    filled = sm[tuple(idx)]
    return ndimage.gaussian_filter(filled, sig)


def read_fieldmap(files, magnitude=None, kind=None) -> dict:
    """→ {"field_hz", "magnitude", "affine", "voxel_mm", "info"} on the field map's own grid."""
    import nibabel as nib
    from .gradcheck import brain_mask
    files = [Path(f) for f in files]
    kind = kind or ("phasediff" if "phasediff" in files[0].name else "phase" if len(files) == 2 else "fieldmap")
    img = nib.load(str(files[0]))
    aff = img.affine
    vox = np.sqrt((aff[:3, :3] ** 2).sum(0))
    get = lambda p: np.asarray(nib.load(str(p)).dataobj, np.float64)  # noqa: E731
    mag = get(magnitude) if magnitude else None
    if mag is not None and mag.ndim == 4:
        mag = mag[..., 0]
    meta = _sidecar(files[0])
    info = {"kind": kind, "files": [str(f) for f in files], "magnitude": str(magnitude) if magnitude else None}
    if kind == "fieldmap":
        f = get(files[0])
        f = f[..., 0] if f.ndim == 4 else f
        units = str(meta.get("Units", "Hz")).lower()
        scale = {"hz": 1.0, "rad/s": 1 / (2 * np.pi), "t": GAMMA_HZ_PER_T}.get(units, 1.0)
        field = f * scale
        mask = brain_mask(mag) if mag is not None else np.abs(field) > 0
        info["units"] = meta.get("Units", "Hz (assumed)")
    else:
        if kind == "phasediff":
            te1, te2 = meta.get("EchoTime1"), meta.get("EchoTime2")
            if te1 is None or te2 is None:
                raise ValueError(f"{files[0].name}: EchoTime1/EchoTime2 missing from the sidecar")
            dte = float(te2) - float(te1)
            raw = get(files[0])
            raw = raw[..., 0] if raw.ndim == 4 else raw
            phi, units = _to_radians(raw, dte)
        else:
            te = [float(_sidecar(f).get("EchoTime")) for f in files]
            dte = te[1] - te[0]
            p1, u1 = _to_radians(get(files[0]), None)
            p2, _ = _to_radians(get(files[1]), None)
            phi, units = np.angle(np.exp(1j * (p2 - p1))), u1
        mask = brain_mask(mag) if mag is not None else np.ones(phi.shape, bool)
        mask = ndimage.binary_erosion(mask, iterations=1) if mask.sum() > 1000 else mask
        unw = unwrap_quality_guided(phi, mask, mag)
        med = float(np.median(unw[mask])) if mask.any() else 0.0
        unw -= 2 * np.pi * np.round(med / (2 * np.pi))     # brain median: the cycle closest to zero
        field = unw / (2 * np.pi * dte)
        info.update({"delta_te_s": dte, "units_detected": units, "unwrapping": "quality-guided (Herráez 2002)",
                     "wrapped_fraction": round(float(np.mean(np.abs(unw - phi)[mask] > 1)), 4)})
    field = _fill_and_smooth(field, mask, vox)
    info["field_hz_percentiles_brain"] = np.round(np.percentile(field[mask], [1, 50, 99]), 1).tolist()
    return {"field_hz": field, "magnitude": mag, "affine": aff, "voxel_mm": vox, "info": info, "mask": mask}


# ----------------------------------------------------------------------------- applying
def unwarp(img: np.ndarray, shift_vox: np.ndarray, axis: int) -> np.ndarray:
    """Undo a shift along ``axis``: out(x) = img(x + d(x)) · (1 + ∂d/∂x) (signal conserved)."""
    coords = np.indices(img.shape, dtype=float)
    coords[axis] += shift_vox
    out = ndimage.map_coordinates(img, coords, order=1, mode="nearest")
    return out * np.clip(1 + np.gradient(shift_vox, axis=axis), 0, None)


def field_to_dwi(fm: dict, b0: np.ndarray, b0_affine: np.ndarray, pe_axis: int, pe_sign: int,
                 readout_s: float, log=print) -> dict:
    """Register the field map to the b0 (via its magnitude), resample the field onto the DWI
    grid and choose the field-to-shift sign from the images. Returns the field in Hz in eddy's
    convention (shift = field × readout × pe_sign voxels), the registered magnitude, and a report."""
    from .gradcheck import brain_mask
    from .register import correlation_ratio, register, resample
    if fm["magnitude"] is None:
        raise ValueError("a magnitude image is needed to align the field map to the diffusion data")
    bm = brain_mask(b0)
    reg = register(b0, b0_affine, fm["magnitude"], fm["affine"], dof=6, fixed_mask=bm, metric=correlation_ratio,
                   levels=((6.0, 4.0, 30000), (3.0, 2.5, 60000)))
    field = resample(fm["field_hz"], fm["affine"], b0.shape, b0_affine, reg.matrix, order=1)
    mag = resample(fm["magnitude"], fm["affine"], b0.shape, b0_affine, reg.matrix, order=1)
    log(f"field map aligned to the b0 (translation {np.round(reg.translation_mm, 1).tolist()} mm)")
    region = ndimage.binary_erosion(bm, iterations=1)
    before = correlation_ratio(b0[region], mag[region])
    scores = {}
    for s in (+1, -1):
        d = s * field * readout_s * pe_sign
        scores[s] = correlation_ratio(unwarp(b0, d, pe_axis)[region], mag[region])
    s = max(scores, key=scores.get)
    # the same test along the other two axes: a wrong phase-encoding axis in the sidecar shows up as
    # a better match when the field is applied along another axis
    axis_scores = {pe_axis: scores[s]}
    for ax in {0, 1, 2} - {pe_axis}:
        axis_scores[ax] = max(correlation_ratio(unwarp(b0, sg * field * readout_s, ax)[region], mag[region])
                              for sg in (+1, -1))
    names = "ijk"
    best_ax = max(axis_scores, key=axis_scores.get)
    if best_ax != pe_axis and axis_scores[best_ax] > axis_scores[pe_axis] + 0.01:
        pe_check = (f"WARNING: the field applied along {names[best_ax]} matches better ({axis_scores[best_ax]:.3f}) "
                    f"than along the phase-encoding axis {names[pe_axis]} ({axis_scores[pe_axis]:.3f}): check the "
                    f"PhaseEncodingDirection in the sidecar")
    else:
        pe_check = (f"{names[pe_axis]} confirmed: " + ", ".join(f"{names[a]} {v:.3f}" for a, v in sorted(axis_scores.items()))
                    + " (b0–magnitude match with the field applied along each axis)")
    log(("[WARNING] " if pe_check.startswith("WARNING") else "") + "phase-encoding axis test: "
        + (pe_check[9:] if pe_check.startswith("WARNING") else pe_check))
    corrected = unwarp(b0, s * field * readout_s * pe_sign, pe_axis)
    vs = float(np.sqrt((b0_affine[:3, :3] ** 2).sum(0))[pe_axis])
    disp_mm = s * field * readout_s * pe_sign * vs
    report = {"reference": "B0 field map (" + fm["info"]["kind"] + ")", **fm["info"],
              "registration_translation_mm": np.round(reg.translation_mm, 2).tolist(),
              "agreement_before": round(float(before), 4), "agreement_after": round(float(scores[s]), 4),
              "agreement_other_sign": round(float(scores[-s]), 4), "sign": s,
              "sign_note": "field sign as measured" if s == 1 else "field sign flipped (vendor phase convention)",
              "max_displacement_mm": round(float(np.percentile(np.abs(disp_mm[bm]), 99)), 2),
              "pe_axis_check": pe_check, "readout_s": readout_s}
    if abs(scores[1] - scores[-1]) < 0.005:
        report["warning"] = ("both field signs match the magnitude image about equally well: the field is "
                             "small or the alignment poor; check the corrected b0")
    if pe_check.startswith("WARNING"):
        report["warning"] = (report.get("warning", "") + " " + pe_check[9:]).strip()
    log(f"field-map correction: b0–magnitude match {before:.3f} → {scores[s]:.3f} "
        f"(other sign {scores[-s]:.3f}); 99th-percentile shift {report['max_displacement_mm']} mm")
    return {"field_hz": s * field, "magnitude": mag, "corrected_b0": corrected, "disp_mm": disp_mm,
            "report": report}


def t1_agreement(b0_before, b0_after, affine, t1_path) -> dict:
    """How well the b0 matches the T1 before and after correction: the T1 is registered rigidly
    to each b0 on its own (correlation ratio) and the best match reported. Unlike the magnitude
    image (acquired with the field map, so similar in contrast and partly distorted itself), the
    T1 is undistorted, so this is an independent check."""
    import nibabel as nib
    from .gradcheck import brain_mask
    from .register import correlation_ratio, register, resample
    t1 = nib.load(str(t1_path))
    t1d = np.asarray(t1.dataobj, np.float32)
    out = {}
    for name, b0 in (("before", b0_before), ("after", b0_after)):
        bm = brain_mask(b0)
        reg = register(b0, affine, t1d, t1.affine, dof=6, fixed_mask=bm, metric=correlation_ratio,
                       levels=((6.0, 4.0, 30000), (3.0, 2.5, 60000)))
        r = resample(t1d, t1.affine, b0.shape, affine, reg.matrix, order=1)
        region = ndimage.binary_erosion(bm, iterations=1)
        out[name] = round(float(correlation_ratio(b0[region], r[region])), 4)
    return out


def intended_for_note(fmap_file, dwi) -> str | None:
    """A note when the field map's sidecar lists IntendedFor files and the DWI is not one of them
    (AOMIC-PIOP2: the phasediff is intended for the fMRI runs only)."""
    side = _sidecar(Path(fmap_file))
    inten = side.get("IntendedFor")
    if not inten:
        return None
    inten = [inten] if isinstance(inten, str) else list(inten)
    if any(Path(str(i)).name == Path(dwi).name for i in inten):
        return None
    shown = ", ".join(Path(str(i)).name for i in inten[:3]) + (" …" if len(inten) > 3 else "")
    return (f"the field map's IntendedFor lists {len(inten)} other file(s) ({shown}), not this DWI; it was used "
            f"because it was given or found, and was acquired in the same session — check the result")


def run_fieldmap(dwi, fmap: dict, out_dir, *, bval=None, sidecar=None, pe_dir=None, readout_time=None, t1=None,
                 log=print) -> dict:
    """Pipeline step: estimate the field in Hz on the DWI grid → outputs like dmri-sdc's. With a T1,
    the b0–T1 agreement before and after correction is added to the report."""
    import nibabel as nib
    from .sidecar import find_sidecar, read_acquisition
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    img = nib.load(str(dwi))
    data = np.asarray(img.dataobj, np.float32)
    bv = np.loadtxt(bval) if bval else np.loadtxt(str(dwi).replace(".nii.gz", ".bval").replace(".nii", ".bval"))
    b0 = data[..., bv < 50].mean(-1) if (bv < 50).any() else data[..., 0]
    acq = read_acquisition(Path(sidecar) if sidecar else find_sidecar(Path(dwi)), pe_dir=pe_dir,
                           readout_time=readout_time)
    if acq.pe_axis is None:
        raise ValueError("the phase-encoding axis is needed for field-map correction (--pe-dir or the sidecar)")
    if not acq.total_readout_time:
        raise ValueError("the total readout time is needed for field-map correction (--readout-time)")
    fm = read_fieldmap(fmap["files"], fmap.get("magnitude"), fmap.get("kind"))
    note = intended_for_note(fmap["files"][0], dwi)
    if note:
        log(f"[NOTE] {note}")
    r = field_to_dwi(fm, b0, img.affine, acq.pe_axis, acq.pe_sign, acq.total_readout_time, log=log)
    if note:
        r["report"]["intended_for_note"] = note
    if t1:
        try:
            ag = t1_agreement(b0, r["corrected_b0"], img.affine, t1)
            r["report"]["t1_agreement_before"], r["report"]["t1_agreement_after"] = ag["before"], ag["after"]
            log(f"b0–T1 match (independent check): {ag['before']:.3f} → {ag['after']:.3f}")
            if ag["after"] < ag["before"] - 0.01:
                r["report"]["warning"] = (r["report"].get("warning", "") + " The corrected b0 matches the T1 less "
                                          "well than the uncorrected one: check the field map.").strip()
        except Exception as exc:  # the check never blocks the correction
            log(f"(b0–T1 check skipped: {exc})")
    stem = "dwi_fieldmap"
    save = lambda a, n: nib.save(nib.Nifti1Image(np.asarray(a, np.float32), img.affine), str(out / n))  # noqa: E731
    paths = {"field_hz": out / f"{stem}_field_hz.nii.gz", "displacement_mm": out / f"{stem}_displacement_mm.nii.gz",
             "b0_pair": out / f"{stem}_b0pair.nii.gz", "report": out / f"{stem}.json"}
    save(r["field_hz"], paths["field_hz"].name)
    save(r["disp_mm"], paths["displacement_mm"].name)
    mag = r["magnitude"] * (np.percentile(r["corrected_b0"], 99) / max(np.percentile(r["magnitude"], 99), 1e-9))
    save(np.stack([r["corrected_b0"], mag], -1), paths["b0_pair"].name)
    paths["report"].write_text(json.dumps(r["report"], indent=2) + "\n", encoding="utf-8")
    return {k: str(v) for k, v in paths.items()} | {"report_data": r["report"]}

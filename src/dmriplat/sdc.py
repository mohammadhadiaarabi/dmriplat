"""Susceptibility distortion correction workflow (topup-equivalent).

main series + reverse phase-encoded b0  →  intensity normalisation → field estimate →
phase-encoding plausibility check → corrected series, field map, QA report.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage

from .findings import Finding
from .gradcheck import brain_mask
from .gradients import B0_THRESHOLD, _read_matrix
from .image import DWImage, load_nifti, save_like
from .preproc.normalize import gain_by_signal_conservation, gain_to_reference
from .preproc.susceptibility import DEFAULT_SCHEDULE, estimate_field, unwarp
from .provenance import write_provenance
from .sidecar import AcquisitionInfo, find_sidecar, read_acquisition

MOTION_CHECK_AGREEMENT = 0.97      # below this, motion between the two scans is estimated
MOTION_STEPS = 8
OVERRELAX = True
MAX_PLAUSIBLE_DISPLACEMENT_MM = 12.0  # 99th percentile in the brain; beyond this a field is
# almost certainly compensating for something else (wrong axis, motion)
T1_ROUTE_WARNING = (
    "The T1-based route (synthetic b0) is experimental. On the one test subject with an "
    "independent check (OpenNeuro ds001226 sub-CON03, which also has a reverse phase-encoded "
    "scan), its field correlated 0.66 with the field from the real reverse scan; applied to both "
    "real scans it raised their agreement only from 0.61 to 0.68 (0.97 with the reverse-scan "
    "field), after removing a uniform ~1 mm shift that this route cannot determine. Prefer a "
    "reverse phase-encoded scan when one exists, and inspect the synthetic b0 and corrected images.")


def _stem(path: Path) -> str:
    name = path.name
    for ext in (".nii.gz", ".nii"):
        if name.endswith(ext):
            return name[: -len(ext)]
    return path.stem


def _b0_mean(image: DWImage, bval_path: Path | None, threshold: float = B0_THRESHOLD):
    n = image.n_volumes
    if bval_path is not None and bval_path.exists():
        b = _read_matrix(bval_path).reshape(-1)
        if len(b) != n:
            raise ValueError(f"{bval_path.name} has {len(b)} values but the image has {n} volumes")
        idx = np.flatnonzero(b <= threshold)
        if idx.size == 0:
            raise ValueError(f"{image.path.name} has no b=0 volume to estimate the field from")
    else:
        idx = np.arange(n)
    return np.mean([image.get_volume(int(i)) for i in idx], axis=0), idx


def _agreement(a, b, mask):
    return float(np.corrcoef(a[mask], b[mask])[0, 1])


MAX_PE_ANGLE_DEG = 10.0


def resample_reverse(b0_r, aff_r, acq_r, shape_m, aff_m, acq_m):
    """Bring the reverse scan's b0 onto the main scan's grid.

    Topup-style estimation needs both images on one grid. When the reverse scan was planned
    separately (re-centred field of view, small rotation: OpenNeuro ds001226 PAT01, 1.7 mm
    / 0.8°), its b0 is interpolated in world coordinates. This is valid only if both scans are
    phase-encoded along (nearly) the same world direction, because each image is distorted
    along its own phase-encoding axis; the polarity is then expressed in the main grid.

    Returns the resampled b0, the mask of main-grid voxels inside the reverse field of view,
    the reverse polarity along the main phase-encoding axis, and a summary."""
    ax_m = aff_m[:3, acq_m.pe_axis] / np.linalg.norm(aff_m[:3, acq_m.pe_axis])
    ax_r = aff_r[:3, acq_r.pe_axis] / np.linalg.norm(aff_r[:3, acq_r.pe_axis])
    cosang = float(np.dot(ax_m, ax_r))
    angle = float(np.degrees(np.arccos(min(1.0, abs(cosang)))))
    if angle > MAX_PE_ANGLE_DEG:
        raise ValueError(f"the scans are phase-encoded along directions {angle:.0f}° apart in the "
                         f"scanner ({acq_m.pe_voxel_code} vs {acq_r.pe_voxel_code}); a reverse "
                         "phase-encoded scan must share the main scan's phase-encoding axis. If a "
                         "sidecar is wrong, override it with --main-pe / --reverse-pe.")
    pe_sign = int(np.sign(cosang)) * acq_r.pe_sign
    M = np.linalg.solve(aff_r, aff_m)  # main voxel -> reverse voxel
    out = ndimage.affine_transform(np.asarray(b0_r, np.float64), M[:3, :3], M[:3, 3], output_shape=shape_m,
                                   order=3, mode="constant", cval=0.0)
    inside = ndimage.affine_transform(np.ones(b0_r.shape, np.float32), M[:3, :3], M[:3, 3],
                                      output_shape=shape_m, order=0, mode="constant", cval=0.0) > 0.5
    out = np.clip(out, 0, None) * inside
    # rigid summary: rotation between the two grids' direction cosines, shift of the grid centres
    R_m = aff_m[:3, :3] / np.linalg.norm(aff_m[:3, :3], axis=0)
    R_r = aff_r[:3, :3] / np.linalg.norm(aff_r[:3, :3], axis=0)
    Rel = R_r @ np.linalg.inv(R_m)
    rot = float(np.degrees(np.arccos(np.clip((np.trace(Rel) - 1) / 2, -1, 1)))) if np.linalg.det(Rel) > 0 else 180.0
    c_m = aff_m @ np.r_[(np.array(shape_m) - 1) / 2, 1]
    c_r = aff_r @ np.r_[(np.array(b0_r.shape) - 1) / 2, 1]
    summary = {"shift_mm": float(np.linalg.norm(c_m[:3] - c_r[:3])), "rotation_deg": rot,
               "pe_axis_angle_deg": angle, "overlap_percent": float(100 * inside.mean()),
               "reverse_polarity_in_main_grid": pe_sign}
    return out, inside, pe_sign, summary


@dataclass
class SDCResult:
    report: dict
    findings: list = field(default_factory=list)
    outputs: dict = field(default_factory=dict)


def run_sdc(main: str | Path, reverse: str | Path | None, out_dir: str | Path, *,
            t1: str | Path | None = None, models_directory=None,
            main_bval=None, main_bvec=None, reverse_bval=None,
            main_json=None, reverse_json=None, main_pe=None, reverse_pe=None,
            main_readout=None, reverse_readout=None, check_pe: bool = True,
            t1_method: str = "synb0", log=print) -> SDCResult:
    """Correct ``main`` using either a reverse phase-encoded scan or, if ``t1`` is given
    instead, the subject's T1: ``t1_method="synb0"`` (default) synthesises an undistorted b0
    from the T1 (Synb0-DisCo) and estimates the field from the pair; ``"register"``
    (experimental) registers the b0 to the T1 along the phase-encoding axis."""
    if (reverse is None) == (t1 is None):
        raise ValueError("give either a reverse phase-encoded scan or a T1 (--t1), not both")
    if t1_method not in ("register", "synb0"):
        raise ValueError("t1_method must be 'register' or 'synb0'")
    if t1 is not None and t1_method == "register":
        return run_sdc_t1_register(main, t1, out_dir, main_bval=main_bval, main_bvec=main_bvec,
                                   main_json=main_json, main_pe=main_pe, main_readout=main_readout,
                                   log=log)
    main, out = Path(main), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    findings: list[Finding] = []
    img_m = load_nifti(main)

    def acq(img, js, pe, ro, label):
        js = Path(js) if js else find_sidecar(img.path)
        a = read_acquisition(js, pe_dir=pe, readout_time=ro)
        if a.pe_axis is None:
            raise ValueError(f"phase-encoding direction of the {label} scan is unknown; give it "
                             f"with --{label}-pe (e.g. j-) or provide its .json sidecar")
        return a

    acq_m = acq(img_m, main_json, main_pe, main_readout, "main")
    p = acq_m.pe_axis
    vs = img_m.voxel_sizes
    mb = Path(main_bval) if main_bval else main.with_name(_stem(main) + ".bval")
    b0_m, idx_m = _b0_mean(img_m, mb)
    synth = None
    regrid = None
    region = np.ones(b0_m.shape, bool)

    if reverse is not None:
        reverse = Path(reverse)
        img_r = load_nifti(reverse)
        acq_r = acq(img_r, reverse_json, reverse_pe, reverse_readout, "reverse")
        same_grid = img_r.shape[:3] == img_m.shape[:3] and np.allclose(img_m.affine, img_r.affine, atol=1e-3)
        if same_grid and acq_m.pe_axis != acq_r.pe_axis:
            if reverse_pe is not None:       # the user set it explicitly: do not second-guess
                raise ValueError(f"the scans are phase-encoded along different axes "
                                 f"({acq_m.pe_voxel_code} vs {acq_r.pe_voxel_code}, the latter from "
                                 "--reverse-pe)")
            # a reverse scan along another axis is almost always a sidecar error (OpenNeuro
            # ds001226 sub-CON02: AP j-, PA i-): use the main axis with the opposite sign
            fixed = "ijk"[acq_m.pe_axis] + ("" if acq_m.pe_sign < 0 else "-")
            msg = (f"the reverse scan's sidecar gives phase encoding {acq_r.pe_voxel_code} but the main scan "
                   f"{acq_m.pe_voxel_code}; a reverse scan along another axis is almost always a metadata "
                   f"error, so {fixed} (the main axis, opposite direction) is used. The image-based check "
                   "below tests the axis; override with --reverse-pe if needed.")
            log(f"[WARNING] {msg}")
            findings.append(Finding("warning", "reverse_pe_axis_mismatch", msg))
            acq_r = read_acquisition(Path(reverse_json) if reverse_json else find_sidecar(img_r.path), pe_dir=fixed,
                                     readout_time=reverse_readout or acq_r.total_readout_time)
        rb = Path(reverse_bval) if reverse_bval else reverse.with_name(_stem(reverse) + ".bval")
        b0_r, idx_r = _b0_mean(img_r, rb if rb.exists() else None)
        pe_sign_r = acq_r.pe_sign
        if not same_grid:
            b0_r, inside, pe_sign_r, regrid = resample_reverse(b0_r, img_r.affine, acq_r, b0_m.shape,
                                                               img_m.affine, acq_m)
            region &= inside
            findings.append(Finding(
                "info", "reverse_resampled",
                f"the reverse phase-encoded scan was acquired on another grid (shift "
                f"{regrid['shift_mm']:.1f} mm, rotation {regrid['rotation_deg']:.1f}°, "
                f"{regrid['overlap_percent']:.0f} % overlap); its b0 was resampled onto the main grid "
                "(cubic) before field estimation"))
            log(f"reverse scan on another grid: shift {regrid['shift_mm']:.2f} mm, rotation "
                f"{regrid['rotation_deg']:.2f}°; resampled onto the main grid")
        pol = [acq_m.pe_sign, pe_sign_r]
        ro = [acq_m.total_readout_time, acq_r.total_readout_time]
        b0_fit = b0_m
        reference = "reverse phase-encoded scan"
    else:
        from .synb0.pipeline import synthesize_b0
        img_t = load_nifti(t1)
        synth = synthesize_b0(b0_m, img_m.affine, img_t.get_data(), img_t.affine,
                              models_directory=models_directory, log=log)
        b0_r, idx_r = synth.synthetic_b0, np.array([], int)
        region = synth.valid
        pol = [acq_m.pe_sign, 1]
        ro = [acq_m.total_readout_time, 0.0]  # synthetic image: no distortion
        # Synb0-DisCo smooths the real b0 (σ 1.15 mm) to match the synthetic image's blur
        b0_fit = ndimage.gaussian_filter(b0_m, 1.15 / vs)
        reference = "synthetic b0 from T1 (Synb0-DisCo)"
        findings.append(Finding("warning", "t1_route_experimental", T1_ROUTE_WARNING))

    # --- intensity normalisation (reference -> main) ---------------------------------------
    # signal conservation, not histograms: the two images are distorted differently
    head = brain_mask(b0_fit * region + b0_r) & region
    gain = gain_by_signal_conservation(b0_fit * region, b0_r * region, head)
    hist_gain, overlap = gain_to_reference(b0_fit[brain_mask(b0_fit) & region],
                                           b0_r[brain_mask(b0_r) & region])
    b0_r = b0_r * gain
    union = brain_mask(b0_fit + b0_r) & region
    log(f"intensity gain for the reference: {gain:.3f} (total-signal ratio; histogram method "
        f"would give {hist_gain:.3f})")

    # With a synthetic reference, stop at 10 mm knots: finer levels chase the synthetic
    # image's local errors (CON03: correlation with the reverse-scan field 0.56 → 0.64).
    schedule = DEFAULT_SCHEDULE if synth is None else DEFAULT_SCHEDULE[:3]

    def fit(axis, ref_img):
        est = estimate_field([b0_fit, ref_img], pol, ro, axis, vs,
                             mask=ndimage.binary_dilation(union, iterations=2) & region,
                             schedule=schedule)
        cm = unwarp(b0_fit, est, pol[0], ro[0])
        cr = unwarp(ref_img, est, pol[1], ro[1])
        factors = [abs(s * ((t if t is not None else (est.t_ref or 1)) / (est.t_ref or 1)))
                   for s, t in zip(pol, ro)]
        # 99th percentile inside the brain: the extreme value sits at the head's edge, where
        # signal is low and the field is poorly determined (20 mm there vs 5 mm inside, CON03)
        max_mm = float(np.percentile(np.abs(est.displacement[union]), 99) * vs[axis] * max(factors))
        return est, cm, cr, _agreement(cm, cr, union), max_mm

    before = _agreement(b0_fit, b0_r, union)
    log(f"agreement of the main b0 with the reference before correction: {before:.4f}")
    est, cm, cr, after, max_mm = fit(p, b0_r)

    refinement = []
    if synth is None and after < MOTION_CHECK_AGREEMENT:
        # head motion between the two scans (ds001226 CON01: about 5 mm, 0.6°): topup estimates it
        # jointly with the field; here field estimation and a rigid alignment of the corrected
        # reverse b0 to the corrected main b0 alternate, the rigid part applied to the raw reverse
        # b0 (exact for motion along the readout and slice axes, a close approximation along the
        # phase-encoding axis for motions of a few mm)
        from .register import register, resample
        b0_r0, total = b0_r, np.eye(4)
        best = (after, est, cm, cr, max_mm, b0_r, np.eye(4))
        for it in range(MOTION_STEPS):
            reg = register(cm, img_m.affine, cr, img_m.affine, dof=6, fixed_mask=union,
                           levels=((4.0, 3.0, 40000), (2.0, 1.5, 80000), (1.5, 1.0, 160000)), init=np.zeros(6))
            # each alternation recovers only part of the motion (the field absorbs the rest: CON01
            # moved 0.5 mm per step for 8 steps), so the step is applied twice (over-relaxed)
            step = reg.matrix @ reg.matrix if OVERRELAX else reg.matrix
            total = total @ step
            b0_r = resample(b0_r0, img_m.affine, b0_m.shape, img_m.affine, total, order=3)
            est, cm, cr, after, max_mm = fit(p, b0_r)
            shift = float(np.linalg.norm(reg.translation_mm))
            refinement.append({"translation_mm": np.round(reg.translation_mm, 3).tolist(),
                               "rotation_deg": np.round(reg.rotation_deg, 3).tolist(),
                               "agreement": round(after, 4), "largest_displacement_mm": round(max_mm, 1)})
            log(f"   motion between the scans, step {it + 1}: shift {shift:.2f} mm, rotation "
                f"{np.abs(reg.rotation_deg).max():.2f}°, agreement {after:.4f}, largest displacement {max_mm:.1f} mm")
            if after > best[0]:
                best = (after, est, cm, cr, max_mm, b0_r, total.copy())
            if shift < 0.2 and np.abs(reg.rotation_deg).max() < 0.2:
                break
        after, est, cm, cr, max_mm, b0_r, total = best
        findings.append(Finding("info", "motion_between_scans",
                                f"Head motion between the main and reverse scans was estimated and removed "
                                f"(net {np.linalg.norm(total[:3, 3]):.1f} mm); agreement {before:.2f} before, "
                                f"{after:.2f} after correction."))
    if synth is not None:
        # alternate field estimation and rigid re-alignment of the synthetic image (topup
        # estimates movement jointly; Synb0-DisCo relies on that to absorb b0→T1 errors)
        from .register import register, resample
        b0_r0, total = b0_r, np.eye(4)
        for it in range(2):
            reg = register(cm, img_m.affine, b0_r, img_m.affine, dof=6, fixed_mask=union,
                           levels=((4.0, 3.0, 40000), (2.0, 1.5, 80000)), init=np.zeros(6))
            total = total @ reg.matrix
            b0_r = resample(b0_r0, img_m.affine, b0_m.shape, img_m.affine, total, order=3)
            est, cm, cr, after, max_mm = fit(p, b0_r)
            refinement.append({"translation_mm": np.round(reg.translation_mm, 3).tolist(),
                               "rotation_deg": np.round(reg.rotation_deg, 3).tolist(),
                               "agreement": round(after, 4)})
            log(f"   rigid refinement {it + 1}: shift {np.linalg.norm(reg.translation_mm):.2f} mm, "
                f"rotation {np.abs(reg.rotation_deg).max():.2f}°, agreement {after:.4f}")
    log(f"after correction (PE axis {'ijk'[p]}): {after:.4f}; largest displacement {max_mm:.1f} mm")

    alternatives = {}
    if check_pe:
        for axis in range(3):
            if axis == p or img_m.shape[axis] < 16:
                continue
            _, _, _, ag, mm = fit(axis, b0_r)
            alternatives["ijk"[axis]] = {"agreement": round(ag, 4), "max_displacement_mm": round(mm, 1)}
            log(f"  check: assuming PE axis {'ijk'[axis]} instead gives {ag:.4f} "
                f"(largest displacement {mm:.1f} mm)")
        better = [a for a, v in alternatives.items()
                  if v["agreement"] > after + 0.005 and v["max_displacement_mm"] <= MAX_PLAUSIBLE_DISPLACEMENT_MM]
        if better:
            findings.append(Finding(
                "warning", "pe_axis_suspect",
                f"The images fit better with phase encoding along axis {better[0]} than along "
                f"the axis given in the metadata ({'ijk'[p]}). The metadata may be wrong; check "
                "the sidecars and re-run with --main-pe" + ("/--reverse-pe" if synth is None else "")
                + " if so."))
        else:
            findings.append(Finding("info", "pe_axis_confirmed",
                                    f"Image check confirms phase encoding along axis {'ijk'[p]}."))
    if max_mm > MAX_PLAUSIBLE_DISPLACEMENT_MM:
        findings.append(Finding("warning", "implausible_field",
                                f"The estimated field displaces signal by up to {max_mm:.0f} mm, "
                                "more than susceptibility normally causes; check phase-encoding "
                                "metadata and for head motion between the scans."))
    # the synthetic image is blurrier than a real b0, which caps its correlation
    threshold = 0.9 if synth is None else 0.85
    if after < threshold:
        findings.append(Finding("warning", "poor_agreement",
                                f"After correction the main b0 and the reference still agree only "
                                f"{after:.2f} (correlation). "
                                + ("Head motion between the scans was modelled; remaining causes: "
                                   "motion within a scan, very different echo times or sequences, or "
                                   "artefacts in one of the b0s." if synth is None else
                                   "Check the b0→T1 alignment and the synthetic b0 image.")))
    min_jac = float((1 + np.array([pol[0], pol[1]])[:, None] * est.displacement_dp[union][None]).min())

    # --- apply to the full main series ------------------------------------------------------
    log("correcting all volumes of the main series...")
    corrected = unwarp(img_m.get_data(), est, pol[0], ro[0])
    stem = _stem(main)
    paths = {
        "dwi": out / f"{stem}_sdc.nii.gz",
        "b0_pair": out / f"{stem}_sdc_b0pair.nii.gz",
        "displacement_mm": out / f"{stem}_sdc_displacement_mm.nii.gz",
        "report": out / f"{stem}_sdc.json",
    }
    save_like(corrected, img_m, paths["dwi"])
    cm_raw = unwarp(b0_m, est, pol[0], ro[0])  # unsmoothed, for QA
    save_like(np.stack([cm_raw, cr], axis=-1), img_m, paths["b0_pair"])
    if synth is not None:
        paths["synthetic_b0"] = out / f"{stem}_sdc_synthetic_b0.nii.gz"
        save_like(b0_r, img_m, paths["synthetic_b0"])
    disp_mm = est.displacement * pol[0] * ((ro[0] or 1) / (est.t_ref or 1)) * vs[p]
    save_like(disp_mm, img_m, paths["displacement_mm"])
    if est.field_hz is not None:
        paths["field_hz"] = out / f"{stem}_sdc_field_hz.nii.gz"
        save_like(est.field_hz, img_m, paths["field_hz"])
    for ext in (".bval", ".bvec"):
        src = main.with_name(stem + ext) if not (ext == ".bval" and main_bval) else Path(main_bval)
        if ext == ".bvec" and main_bvec:
            src = Path(main_bvec)
        if src.exists():
            dst = out / f"{stem}_sdc{ext}"
            shutil.copyfile(src, dst)  # distortion is along PE only: gradients unchanged
            paths[ext[1:]] = dst

    hz = est.field_hz[union] if est.field_hz is not None else None
    report = {
        "main": str(main), "reference": reference, "reverse_regridded": regrid,
        "reverse": None if reverse is None else str(reverse), "t1": None if t1 is None else str(t1),
        "pe_axis": "ijk"[p], "polarities": pol, "readout_times_s": ro,
        "b0_volumes_used": {"main": idx_m.tolist(), "reverse": idx_r.tolist()},
        "reverse_gain": round(gain, 5), "reverse_gain_method": "total-signal ratio",
        "reverse_gain_histogram_method": round(hist_gain, 5),
        ("synthetic_reference_rigid_refinement" if synth is not None else "motion_between_scans"): refinement,
        "agreement_before": round(before, 4), "agreement_after": round(after, 4),
        "max_displacement_mm": round(max_mm, 2), "min_jacobian": round(min_jac, 3),
        "field_hz_percentiles": None if hz is None else
        {k: round(float(np.percentile(hz, q)), 1) for k, q in (("p2", 2), ("p50", 50), ("p98", 98))},
        "pe_axis_check": alternatives,
        "levels": est.history,
        "findings": [f.to_dict() for f in findings],
    }
    paths["report"].write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_provenance(paths["dwi"], "susceptibility_correction",
                     [str(main), str(reverse if reverse is not None else t1)],
                     {"reference": reference, "pe_axis": "ijk"[p], "polarities": pol,
                      "readout_times_s": ro, "reference_gain": gain,
                      "reference_gain_method": "total-signal ratio", "jacobian_modulation": True},
                     ["topup"] + (["synb0", "synb0_2020", "mni2009c"] if synth is not None else []),
                     {k: report[k] for k in ("agreement_before", "agreement_after",
                                             "max_displacement_mm", "min_jacobian")})
    for f in findings:
        log(str(f))
    return SDCResult(report=report, findings=findings, outputs={k: str(v) for k, v in paths.items()})


T1_REGISTER_NOTE = (
    "The T1-registration route (b0 registered to the T1 along the phase-encoding axis) is "
    "experimental. On five OpenNeuro ds001226 subjects that also have a reverse phase-encoded "
    "scan, its field correlated only 0.11-0.51 (mean 0.35) with the field from the real reverse "
    "scan, and the corrected b0 matched the reverse-scan correction better than the uncorrected "
    "b0 in 1 of 5 subjects (mean 0.867 vs 0.901 uncorrected). Prefer a reverse phase-encoded scan "
    "or a field map, and inspect the corrected b0 against the T1.")


def run_sdc_t1_register(main: str | Path, t1: str | Path, out_dir: str | Path, *, main_bval=None,
                        main_bvec=None, main_json=None, main_pe=None, main_readout=None,
                        log=print) -> SDCResult:
    """Fieldmap-less correction: register the mean b0 to the subject's T1, along the
    phase-encoding axis only (dmriplat.sdc_t1). No models to install."""
    from .sdc_t1 import estimate_from_t1

    main, out = Path(main), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    findings: list[Finding] = []
    img_m = load_nifti(main)
    js = Path(main_json) if main_json else find_sidecar(img_m.path)
    acq_m = read_acquisition(js, pe_dir=main_pe, readout_time=main_readout)
    if acq_m.pe_axis is None:
        raise ValueError("phase-encoding direction of the main scan is unknown; give it with "
                         "--main-pe (e.g. j-) or provide its .json sidecar")
    p, vs = acq_m.pe_axis, img_m.voxel_sizes
    mb = Path(main_bval) if main_bval else main.with_name(_stem(main) + ".bval")
    b0_m, idx_m = _b0_mean(img_m, mb)
    data = img_m.get_data()
    dw = np.setdiff1d(np.arange(img_m.n_volumes), idx_m)
    dwi_mean = data[..., dw].mean(-1) if dw.size else data.mean(-1)
    img_t = load_nifti(t1)
    res = estimate_from_t1(b0_m, img_m.affine, dwi_mean, img_t.get_data(), img_t.affine,
                           pe_axis=p, pe_sign=acq_m.pe_sign, readout_time=acq_m.total_readout_time,
                           log=log)
    est, region = res.estimate, ndimage.binary_dilation(res.mask, iterations=2)
    cm = unwarp(b0_m, est, acq_m.pe_sign, acq_m.total_readout_time)
    before = _agreement(b0_m, res.target, res.mask)
    after = _agreement(cm, res.target, res.mask)
    max_mm = float(np.percentile(np.abs(est.displacement[res.mask]), 99) * vs[p])
    min_jac = float((1 + acq_m.pe_sign * est.displacement_dp[res.mask]).min())
    log(f"b0 vs inverted T1: correlation {before:.4f} before, {after:.4f} after; largest "
        f"displacement {max_mm:.1f} mm")
    findings.append(Finding("warning", "t1_route_experimental", T1_REGISTER_NOTE))
    if max_mm > MAX_PLAUSIBLE_DISPLACEMENT_MM:
        findings.append(Finding("warning", "implausible_field",
                                f"The estimated field displaces signal by up to {max_mm:.0f} mm, more than "
                                "susceptibility normally causes; check the T1→b0 alignment and the "
                                "phase-encoding direction in the sidecar."))
    if after <= before:
        findings.append(Finding("warning", "no_improvement",
                                f"Registration to the T1 did not improve the match (correlation {before:.2f} → "
                                f"{after:.2f}); check the T1 and the phase-encoding direction."))

    log("correcting all volumes of the main series...")
    corrected = unwarp(data, est, acq_m.pe_sign, acq_m.total_readout_time)
    stem = _stem(main)
    paths = {"dwi": out / f"{stem}_sdc.nii.gz", "b0_pair": out / f"{stem}_sdc_b0pair.nii.gz",
             "t1_on_b0": out / f"{stem}_sdc_t1.nii.gz",
             "displacement_mm": out / f"{stem}_sdc_displacement_mm.nii.gz",
             "report": out / f"{stem}_sdc.json"}
    save_like(corrected, img_m, paths["dwi"])
    save_like(np.stack([cm, res.target], axis=-1), img_m, paths["b0_pair"])
    save_like(res.t1_on_b0, img_m, paths["t1_on_b0"])
    disp_mm = est.displacement * acq_m.pe_sign * vs[p]   # same convention as the reverse-scan route
    save_like(disp_mm, img_m, paths["displacement_mm"])
    if est.field_hz is not None:
        paths["field_hz"] = out / f"{stem}_sdc_field_hz.nii.gz"
        save_like(est.field_hz, img_m, paths["field_hz"])
    for ext in (".bval", ".bvec"):
        src = Path(main_bval) if (ext == ".bval" and main_bval) else (
            Path(main_bvec) if (ext == ".bvec" and main_bvec) else main.with_name(stem + ext))
        if src.exists():
            dst = out / f"{stem}_sdc{ext}"
            shutil.copyfile(src, dst)
            paths[ext[1:]] = dst
    reference = "subject T1 (registration along the phase-encoding axis)"
    report = {
        "main": str(main), "reference": reference, "method": "t1_register", "t1": str(t1), "reverse": None,
        "pe_axis": "ijk"[p], "polarities": [acq_m.pe_sign], "readout_times_s": [acq_m.total_readout_time],
        "b0_volumes_used": {"main": idx_m.tolist()},
        "t1_to_b0_rigid": res.rigid,
        "agreement_before": round(before, 4), "agreement_after": round(after, 4),
        "agreement_measure": "correlation of the b0 with the contrast-inverted T1 inside the brain",
        "max_displacement_mm": round(max_mm, 2), "min_jacobian": round(min_jac, 3),
        "levels": res.history, "findings": [f.to_dict() for f in findings],
    }
    paths["report"].write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_provenance(paths["dwi"], "susceptibility_correction", [str(main), str(t1)],
                     {"reference": reference, "pe_axis": "ijk"[p], "polarity": acq_m.pe_sign,
                      "readout_time_s": acq_m.total_readout_time, "jacobian_modulation": True},
                     ["syn", "syn_sdc"],
                     {k: report[k] for k in ("agreement_before", "agreement_after",
                                             "max_displacement_mm", "min_jacobian")})
    for f in findings:
        log(str(f))
    return SDCResult(report=report, findings=findings, outputs={k: str(v) for k, v in paths.items()})

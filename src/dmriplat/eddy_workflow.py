"""dmri-eddy workflow: motion + eddy currents (+ susceptibility) in one resampling."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from .gradcheck import brain_mask
from .gradients import GradientTable
from .image import load_nifti, save_like
from .preproc.eddy import correct_series
from .provenance import write_provenance
from .sidecar import find_sidecar, read_acquisition


def _stem(path: Path) -> str:
    for ext in (".nii.gz", ".nii"):
        if path.name.endswith(ext):
            return path.name[: -len(ext)]
    return path.stem


def framewise_displacement(rigid: np.ndarray, radius_mm: float = 50.0) -> np.ndarray:
    """Power et al. (NeuroImage 2012): Σ|Δtranslation| + radius × Σ|Δrotation (rad)|."""
    d = np.diff(rigid, axis=0, prepend=rigid[:1])
    return np.abs(d[:, :3]).sum(1) + radius_mm * np.abs(np.radians(d[:, 3:6])).sum(1)


def contrast_check(before, after, grad, mask) -> dict:
    """Mean DW / b0 signal ratio per shell inside the brain, before and after correction.

    Motion correction moves signal but must not change a shell's level relative to the b0s;
    a change of more than a few per cent means intensities were rescaled per shell (the 0.12.3
    bug: −38 % on a drifting scan, so all diffusivities came out about twice too high).
    "before" is drift-corrected independently of eddy: the raw b0 levels are fitted in time
    (same model as eddy) and each raw volume divided by the curve, so a drifting scan does not
    raise a false alarm and eddy's own factors are not taken on trust."""
    inner = ndimage.binary_erosion(mask, iterations=2)
    if inner.sum() < 100:
        inner = mask
    n = before.shape[-1]
    raw = np.array([float(before[..., v][inner].mean()) for v in range(n)])
    cor = np.array([float(after[..., v][inner].mean()) for v in range(n)])
    b0 = np.flatnonzero(grad.is_b0)
    if not len(b0):
        return {}
    if len(b0) >= 2:
        coef = np.polyfit(b0.astype(float), raw[b0] / raw[b0[0]], 2 if len(b0) >= 3 else 1)
        curve = np.clip(np.polyval(coef, np.arange(n, dtype=float)), 1e-3, None)
        raw = raw / curve
    out = {}
    for sh in grad.shells():
        idx = np.array(sh["indices"])
        if grad.is_b0[idx[0]]:
            continue
        r0 = raw[idx].mean() / max(raw[b0].mean(), 1e-9)
        r1 = cor[idx].mean() / max(cor[b0].mean(), 1e-9)
        out[f"{sh['b']:g}"] = {"before": round(float(r0), 4), "after": round(float(r1), 4),
                               "change": round(float(r1 / max(r0, 1e-9) - 1), 4)}
    return out


def run_eddy(dwi: str | Path, out_dir: str | Path, *, bval=None, bvec=None, sidecar=None,
             pe_dir=None, readout_time=None, field_hz=None, order: str = "linear",
             iterations: int = 5, replace_outliers: bool = True, slice_axis: int | None = None,
             log=print) -> dict:
    dwi, out = Path(dwi), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    img = load_nifti(dwi)
    stem = _stem(dwi)
    bval = Path(bval) if bval else dwi.with_name(stem + ".bval")
    bvec = Path(bvec) if bvec else dwi.with_name(stem + ".bvec")
    grad = GradientTable.from_fsl(bval, bvec, img.affine)
    if grad.n != img.n_volumes:
        raise ValueError(f"{grad.n} gradient entries but {img.n_volumes} volumes")
    js = Path(sidecar) if sidecar else find_sidecar(dwi)
    acq = read_acquisition(js, pe_dir=pe_dir, readout_time=readout_time)
    if acq.pe_axis is None:
        raise ValueError("phase-encoding direction unknown: give --pe-dir or the .json sidecar")
    meta = {}
    if js and Path(js).exists():
        meta = json.loads(Path(js).read_text(encoding="utf-8"))
    if slice_axis is None:
        sed = str(meta.get("SliceEncodingDirection", "k")).strip("+-")
        slice_axis = "ijk".index(sed[0]) if sed and sed[0] in "ijk" else 2

    data = img.get_data()
    susc = susc_dp = None
    if field_hz is not None:
        f = load_nifti(field_hz)
        if f.shape[:3] != img.shape[:3] or not np.allclose(f.affine, img.affine, atol=1e-3):
            raise ValueError("the field map is not on the series' voxel grid")
        if acq.total_readout_time is None:
            raise ValueError("a field map in Hz needs the total readout time (--readout-time)")
        susc = f.get_volume(0) * acq.total_readout_time * acq.pe_sign  # voxels along PE
        susc_dp = np.gradient(susc, axis=acq.pe_axis)
        log(f"using susceptibility field {Path(field_hz).name} (one resampling for all corrections)")

    mask = ndimage.binary_dilation(brain_mask(data[..., ~grad.is_b0].mean(-1)), iterations=1)
    res = correct_series(data, img.affine, grad.bvals, grad.bvecs, grad.is_b0, grad.shells(),
                         acq.pe_axis, mask, susc=susc, susc_dp=susc_dp, order=order,
                         iterations=iterations, replace_outliers=replace_outliers,
                         slice_axis=slice_axis, log=log)

    rigid = np.array([p.rigid for p in res.params])
    ec = np.array([p.ec for p in res.params])
    scale = np.array([p.scale for p in res.params])
    fd = framewise_displacement(rigid)
    corrected_grad = GradientTable(grad.bvals, res.bvecs, source="eddy", b0_threshold=grad.b0_threshold)
    paths = {
        "dwi": out / f"{stem}_eddy.nii.gz", "bval": out / f"{stem}_eddy.bval",
        "bvec": out / f"{stem}_eddy.bvec", "grad_mrtrix": out / f"{stem}_eddy.b",
        "params": out / f"{stem}_eddy_parameters.tsv", "outliers": out / f"{stem}_eddy_outliers.tsv",
        "report": out / f"{stem}_eddy.json",
    }
    save_like(res.corrected, img, paths["dwi"])
    corrected_grad.save_fsl(paths["bval"], paths["bvec"], img.affine)
    corrected_grad.save_mrtrix(paths["grad_mrtrix"])
    ec_names = [f"ec{i + 1}" for i in range(ec.shape[1])]
    with open(paths["params"], "w", encoding="utf-8") as f:
        f.write("\t".join(["volume", "bval", "tx_mm", "ty_mm", "tz_mm", "rx_deg", "ry_deg", "rz_deg",
                           *ec_names, "drift_correction", "framewise_displacement_mm"]) + "\n")
        for v in range(len(rigid)):
            f.write("\t".join([str(v), f"{grad.bvals[v]:g}", *[f"{x:.4f}" for x in rigid[v]],
                               *[f"{x:.4f}" for x in ec[v]], f"{scale[v]:.4f}", f"{fd[v]:.4f}"]) + "\n")
    with open(paths["outliers"], "w", encoding="utf-8") as f:
        f.write("volume\tslice\tdropout_z\n")
        for v, s in np.argwhere(res.outliers):
            f.write(f"{v}\t{s}\t{res.slice_z[v, s]:.2f}\n")
    n_dw = int((~grad.is_b0).sum())
    report = {
        "input": str(dwi), "pe_axis": "ijk"[acq.pe_axis], "slice_axis": "ijk"[slice_axis],
        "eddy_current_model": order, "iterations": iterations,
        "susceptibility_field": None if field_hz is None else str(field_hz),
        "motion": {
            "max_translation_mm": round(float(np.abs(rigid[:, :3]).max()), 3),
            "max_rotation_deg": round(float(np.abs(rigid[:, 3:]).max()), 3),
            "mean_framewise_displacement_mm": round(float(fd.mean()), 3),
            "max_framewise_displacement_mm": round(float(fd.max()), 3),
            "volumes_fd_over_0.5mm": int((fd > 0.5).sum()),
            "note": ("Framewise displacement sums volume-to-volume changes, so it includes "
                     "estimation jitter (about 0.1-0.2 mm or degrees per volume in testing) and "
                     "overstates real motion; compare it only across subjects processed the "
                     "same way. The parameter traces show slow drift and sudden movements."),
        },
        "outliers": {"slices_replaced": int(res.outliers.sum()),
                     "volumes_affected": int(res.outliers.any(1).sum()),
                     "percent_of_dw_slices": round(100 * float(res.outliers.sum()) /
                                                  max(1, n_dw * res.outliers.shape[1]), 3)},
        "b_vector_rotation_max_deg": round(float(np.degrees(np.arccos(np.clip(
            np.abs(np.einsum("ij,ij->i", res.bvecs[~grad.is_b0], grad.bvecs[~grad.is_b0])), -1, 1))).max()), 3),
        "history": res.history,
        "signal_drift": res.drift,
        "diffusion_contrast": contrast_check(data, res.corrected, grad, mask),
    }
    paths["report"].write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    cites = ["eddy", "eddy_repol"] if replace_outliers else ["eddy"]
    if field_hz is not None:
        cites.append("topup")
    write_provenance(paths["dwi"], "eddy_motion_correction",
                     [str(dwi)] + ([str(field_hz)] if field_hz else []),
                     {"eddy_current_model": order, "iterations": iterations,
                      "outlier_replacement": replace_outliers, "outlier_z": 4.0,
                      "prediction": "per-shell spherical harmonics, leave-one-out",
                      "b_vectors_rotated": True}, cites, report["motion"])
    return {"report": report, "outputs": {k: str(v) for k, v in paths.items()}}

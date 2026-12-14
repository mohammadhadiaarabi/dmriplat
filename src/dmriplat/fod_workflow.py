"""dmri-fod workflow: response functions → multi-tissue CSD → peaks, written in MRtrix3-compatible form."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .gradcheck import brain_mask
from .gradients import GradientTable
from .image import load_nifti, save_like
from .models.csd import Response, find_peaks, fit_csd, forward_matrix, shell_index
from .models.response import estimate_responses
from .provenance import write_provenance


def _stem(path: Path) -> str:
    for ext in (".nii.gz", ".nii"):
        if path.name.endswith(ext):
            return path.name[: -len(ext)]
    return path.stem


def choose_tissues(shell_b: np.ndarray, available: dict) -> list:
    """As many tissues as distinct b-values (b=0 included): WM, then CSF, then GM."""
    n = len(shell_b)
    order = [t for t in ("wm", "csf", "gm") if t in available]
    return order[:max(1, min(n, len(order)))]


def supported_lmax(bvals, bvecs, responses: dict, lmax: int = 8) -> int:
    """Largest even lmax ≤ the requested one for which the multi-tissue forward model has full
    column rank (the solver needs every coefficient determined): 30 directions → 6."""
    while lmax > 2:
        a, _ = forward_matrix(bvals, bvecs, responses, lmax)
        if np.linalg.matrix_rank(a) == a.shape[1]:
            return lmax
        lmax -= 2
    return lmax


def run_fod(dwi, out_dir, *, bval=None, bvec=None, mask=None, lmax: int = 8, responses: dict | None = None,
            tissues=None, n_peaks: int = 3, workers=None, log=print) -> dict:
    dwi, out = Path(dwi), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    img = load_nifti(dwi)
    stem = _stem(dwi)
    grad = GradientTable.from_fsl(Path(bval) if bval else dwi.with_name(stem + ".bval"),
                                  Path(bvec) if bvec else dwi.with_name(stem + ".bvec"), img.affine)
    data = img.get_data()
    bvals, bvecs = grad.bvals, grad.bvecs  # world (scanner RAS+) frame, as MRtrix uses
    if mask is None:
        mask = brain_mask(data[..., ~grad.is_b0].mean(-1))
    shell_b, _ = shell_index(bvals)
    timings, outputs, report = {}, {}, {"shells": [round(float(b)) for b in shell_b]}

    t = time.time()
    if responses is None:
        log("── response functions")
        est = estimate_responses(data, bvals, bvecs, mask, log=log)
        responses = {"wm": est.wm, "gm": est.gm, "csf": est.csf}
        p = out / f"{stem}_response_voxels.nii.gz"
        save_like(est.labels.astype(np.float32), img, p)
        outputs["response_voxels"] = str(p)
        report["response_estimation"] = est.report
    else:
        report["response_estimation"] = "supplied"
    for name, r in responses.items():
        p = out / f"{stem}_response_{name}.txt"
        r.save(p)
        outputs[f"response_{name}"] = str(p)
    timings["responses_s"] = round(time.time() - t, 1)

    use = tissues or choose_tissues(shell_b, responses)
    # largest lmax the directions support (e.g. 30 directions: lmax 6, as MRtrix chooses for them)
    requested = lmax
    lmax = supported_lmax(bvals, bvecs, {k: responses[k] for k in use}, lmax)
    if lmax != requested:
        report["lmax_note"] = (f"lmax reduced from {requested} to {lmax}: the directions per shell do not "
                               f"determine {requested}th-order harmonics")
        log(f"[INFO] {report['lmax_note']}")
    log(f"── multi-tissue CSD: tissues {use}, lmax {lmax}, {int(mask.sum())} voxels")
    t = time.time()
    fit = fit_csd(data, bvals, bvecs, mask, {k: responses[k] for k in use}, lmax=lmax, workers=workers)
    timings["csd_s"] = round(time.time() - t, 1)

    t = time.time()
    m = fit.mask
    pv, pa = find_peaks(fit.wm_fod()[m], lmax, n_peaks=n_peaks, rel_threshold=0.1, abs_threshold=0.1)
    timings["peaks_s"] = round(time.time() - t, 1)
    peaks = np.full(mask.shape + (3 * n_peaks,), np.nan, np.float32)
    peaks[m] = (pv * pa[..., None]).reshape(-1, 3 * n_peaks)  # MRtrix sh2peaks style: scaled by amplitude
    for name, arr in (("wmfod", fit.wm_fod()), ("peaks", peaks), ("residual", fit.rms),
                      ("mask", mask.astype(np.float32))):
        p = out / f"{stem}_{name}.nii.gz"
        save_like(np.asarray(arr, np.float32), img, p)
        outputs[name] = str(p)
    fractions = {}
    for tname in use:
        v = fit.tissue(tname)
        if tname != "wm":
            p = out / f"{stem}_{tname}.nii.gz"
            k = fit.layout.n_wm + [x for x in fit.layout.tissues if x != "wm"].index(tname)
            save_like(fit.coefs[..., k][..., None].astype(np.float32), img, p)  # l=0 coefficient, as MRtrix writes it
            outputs[tname] = str(p)
        fractions[tname] = v
    total = sum(fractions.values())
    tissue_rgb = np.stack([np.where(total > 0, fractions.get(k, 0 * total) / np.maximum(total, 1e-6), 0)
                           for k in ("csf", "gm", "wm")], -1)  # red CSF, green GM, blue WM (MRtrix habit)
    p = out / f"{stem}_tissue_rgb.nii.gz"
    save_like(np.clip(tissue_rgb, 0, 1).astype(np.float32), img, p)
    outputs["tissue_rgb"] = str(p)

    n_found = np.isfinite(pa).sum(-1)
    report.update({
        "tissues": fit.layout.tissues, "lmax": lmax, "voxels": int(m.sum()),
        "responses": {k: {"shells": [round(float(b)) for b in r.shells],
                          "coefs": np.round(r.coefs, 3).tolist()} for k, r in responses.items()},
        "tissue_signal_fraction_median": {k: round(float(np.median(v[m])), 3) for k, v in fractions.items()},
        "residual_rms_median": round(float(np.median(fit.rms[m])), 4),
        "peaks_per_voxel_percent": {str(k): round(100 * float((n_found == k).mean()), 1)
                                    for k in range(n_peaks + 1)},
        "timings": timings,
        "conventions": "SH: MRtrix3 basis and order, scanner RAS+ frame; peaks: x,y,z × amplitude "
                       "per peak (NaN if absent), RAS+; responses: MRtrix text format",
    })
    (out / f"{stem}_fod.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    outputs["report"] = str(out / f"{stem}_fod.json")
    write_provenance(out / f"{stem}_wmfod.nii.gz", "msmt_csd", [str(dwi)],
                     {"lmax": lmax, "tissues": use, "constraint_directions": 300,
                      "solver": "exact non-negativity-constrained least squares (dual NNLS)"},
                     ["msmt_csd", "csd", "response_dhollander", "response_tournier"],
                     {k: report[k] for k in ("tissue_signal_fraction_median", "residual_rms_median")})
    return {"report": report, "outputs": outputs, "fit": fit, "peaks": (pv, pa)}


def fod_main(argv=None) -> int:
    import argparse
    import sys
    p = argparse.ArgumentParser(
        prog="dmri-fod",
        description="Fibre orientation distributions by multi-shell multi-tissue constrained spherical "
                    "deconvolution (Jeurissen 2014), with automatic WM/GM/CSF response functions. "
                    "Outputs open directly in MRtrix3 (same SH basis and frame).")
    p.add_argument("input", help="preprocessed 4D series (with rotated .bvec)")
    p.add_argument("-o", "--out", required=True)
    p.add_argument("--bval")
    p.add_argument("--bvec")
    p.add_argument("--mask", help="brain mask (default: computed)")
    p.add_argument("--lmax", type=int, default=8)
    p.add_argument("--wm", help="WM response file (e.g. a group average); with --gm/--csf skips estimation")
    p.add_argument("--gm")
    p.add_argument("--csf")
    p.add_argument("--tissues", help="comma list to use, e.g. wm,csf (default: as many as b-values allow)")
    p.add_argument("--peaks", type=int, default=3)
    a = p.parse_args(argv)
    responses = None
    if a.wm:
        responses = {k: Response.load(v) for k, v in (("wm", a.wm), ("gm", a.gm), ("csf", a.csf)) if v}
    mask = None
    if a.mask:
        mask = load_nifti(a.mask).get_data() > 0
    res = run_fod(a.input, a.out, bval=a.bval, bvec=a.bvec, mask=mask, lmax=a.lmax, responses=responses,
                  tissues=a.tissues.split(",") if a.tissues else None, n_peaks=a.peaks,
                  log=lambda m: print(m, file=sys.stderr))
    r = {k: v for k, v in res["report"].items() if k not in ("responses", "response_estimation")}
    print(json.dumps(r, indent=2))
    return 0

"""dmri-gqi and dmri-track workflows."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from .gradcheck import brain_mask
from .gradients import GradientTable
from .image import load_nifti, save_like
from .models.gqi import DEFAULT_LENGTH_RATIO, fit_gqi
from .provenance import write_provenance


def _stem(path: Path) -> str:
    for ext in (".nii.gz", ".nii"):
        if path.name.endswith(ext):
            return path.name[: -len(ext)]
    return path.stem


def run_gqi(dwi, out_dir, *, bval=None, bvec=None, mask=None, length_ratio=DEFAULT_LENGTH_RATIO,
            n_peaks: int = 5, refine: bool = True) -> dict:
    dwi, out = Path(dwi), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    img = load_nifti(dwi)
    stem = _stem(dwi)
    grad = GradientTable.from_fsl(Path(bval) if bval else dwi.with_name(stem + ".bval"),
                                  Path(bvec) if bvec else dwi.with_name(stem + ".bvec"), img.affine)
    data = img.get_data()
    if mask is None:
        mask = brain_mask(data[..., ~grad.is_b0].mean(-1))
    t = time.time()
    fit = fit_gqi(data, grad.bvals, grad.bvecs, mask, length_ratio=length_ratio, n_peaks=n_peaks, refine=refine)
    secs = round(time.time() - t, 1)
    peaks = np.where(np.isfinite(fit.peaks), fit.peaks * fit.qa[..., None], np.nan)
    maps = {"qa": fit.qa, "nqa": fit.nqa, "iso": fit.iso, "gfa": fit.gfa,
            "peaks": peaks.reshape(mask.shape + (-1,)), "mask": mask.astype(np.float32)}
    outputs = {}
    for name, arr in maps.items():
        p = out / f"{stem}_gqi_{name}.nii.gz"
        save_like(np.asarray(arr, np.float32), img, p)
        outputs[name] = str(p)
    m = fit.mask
    n_fib = (fit.qa[m] > 0.1 * np.percentile(fit.qa[..., 0][m], 99.5)).sum(-1)
    report = {"method": "GQI (Yeh 2010)", "length_ratio": length_ratio, "six_D_mm2_s": 0.01506,
              "peak_refinement": refine, "z0": fit.z0, "seconds": secs,
              "qa_first_median": round(float(np.median(fit.qa[..., 0][m])), 4),
              "gfa_median": round(float(np.median(fit.gfa[m])), 4),
              "fibres_per_voxel_percent (QA > 10% of brain max)":
                  {str(k): round(100 * float((n_fib == k).mean()), 1) for k in range(n_peaks + 1)},
              "conventions": "peaks: x,y,z × QA per fibre, world RAS+, NaN if absent; qa: one volume per fibre"}
    (out / f"{stem}_gqi.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    outputs["report"] = str(out / f"{stem}_gqi.json")
    write_provenance(out / f"{stem}_gqi_qa.nii.gz", "gqi", [str(dwi)],
                     {"length_ratio": length_ratio, "n_peaks": n_peaks, "refine": refine}, ["gqi"],
                     {k: report[k] for k in ("qa_first_median", "gfa_median")})
    return {"report": report, "outputs": outputs, "fit": fit}


def gqi_main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="dmri-gqi", description="Generalized q-sampling imaging (Yeh 2010): "
                                "QA, ISO, GFA and fibre peaks for any sampling scheme (single/multi-shell, DSI).")
    p.add_argument("input")
    p.add_argument("-o", "--out", required=True)
    p.add_argument("--bval")
    p.add_argument("--bvec")
    p.add_argument("--mask")
    p.add_argument("--length-ratio", type=float, default=DEFAULT_LENGTH_RATIO,
                   help="diffusion sampling length ratio (default 1.25)")
    p.add_argument("--peaks", type=int, default=5)
    p.add_argument("--grid-peaks", action="store_true", help="keep peaks on the 642-direction grid (as DSI Studio)")
    a = p.parse_args(argv)
    mask = load_nifti(a.mask).get_data() > 0 if a.mask else None
    res = run_gqi(a.input, a.out, bval=a.bval, bvec=a.bvec, mask=mask, length_ratio=a.length_ratio,
                  n_peaks=a.peaks, refine=not a.grid_peaks)
    print(json.dumps(res["report"], indent=2))
    return 0


def track_main(argv=None) -> int:
    from .tracking import TrackingParams, save_streamlines, track
    p = argparse.ArgumentParser(
        prog="dmri-track",
        description="Deterministic tractography (Yeh 2013 QA-guided scheme) on a peaks image from dmri-gqi "
                    "(metric QA) or dmri-fod (metric FOD amplitude). Output .tck (MRtrix3) or .trk (TrackVis).")
    p.add_argument("peaks", help="*_gqi_peaks.nii.gz or *_peaks.nii.gz (vectors × metric, world frame)")
    p.add_argument("output", help="streamlines .tck or .trk")
    p.add_argument("--mask", help="tracking mask (default: voxels with any peak)")
    p.add_argument("--seed", help="seed mask (default: tracking mask)")
    p.add_argument("--n", type=int, default=100000, help="streamlines to keep (default 100000)")
    p.add_argument("--threshold", type=float, help="metric threshold (default 0.6 × Otsu of the first peak)")
    p.add_argument("--angle", type=float, default=60.0)
    p.add_argument("--step", type=float, default=0.5, help="step in voxels (default 0.5)")
    p.add_argument("--smoothing", type=float, default=0.0)
    p.add_argument("--min-length", type=float, default=30.0)
    p.add_argument("--max-length", type=float, default=300.0)
    p.add_argument("--euler", action="store_true", help="one direction per step (as in the paper); default midpoint rule")
    p.add_argument("--random-seed", type=int, default=0)
    a = p.parse_args(argv)
    img = load_nifti(a.peaks)
    pk = img.get_data()
    k = pk.shape[-1] // 3
    vec = pk.reshape(pk.shape[:3] + (k, 3))
    metric = np.linalg.norm(np.nan_to_num(vec), axis=-1)
    mask = load_nifti(a.mask).get_data() > 0 if a.mask else metric[..., 0] > 0
    seed = load_nifti(a.seed).get_data() > 0 if a.seed else None
    prm = TrackingParams(threshold=a.threshold, angle_deg=a.angle, step_vox=a.step, smoothing=a.smoothing,
                         min_length_mm=a.min_length, max_length_mm=a.max_length, n_tracts=a.n,
                         integrator="euler" if a.euler else "rk2", seed=a.random_seed)
    t = time.time()
    res = track(vec, metric, mask, img.affine, prm, seed_mask=seed, log=lambda m: print(m, file=sys.stderr))
    save_streamlines(res.streamlines, a.output, reference_img=__import__("nibabel").load(a.peaks))
    stats = dict(res.stats, seconds=round(time.time() - t, 1), parameters={
        k2: v for k2, v in vars(prm).items()})
    Path(str(a.output) + ".json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))
    return 0

"""dmri-micro: microstructure maps from a preprocessed series — DTI, DKI, free-water DTI, NODDI.

The models that the acquisition supports are chosen automatically:

| model | needs | shells used |
|---|---|---|
| DTI | ≥ 6 directions | b ≤ 1500 |
| DKI | ≥ 2 non-zero shells, max b ≥ 1500, ≥ 15 directions | b ≤ 3000 |
| free-water DTI | multi-shell (Hoy 2014) if ≥ 2 shells ≤ 2000 (else ≤ 3000), otherwise single shell (Pasternak 2009, experimental) | b ≤ 2000 |
| NODDI | ≥ 2 non-zero shells | b ≤ 3000 |

Requested models the data cannot support are skipped with a reason in the report.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

FW_NO_TISSUE = 0.9   # free-water fraction above which no tissue-tensor values are reported

from .gradcheck import brain_mask
from .gradients import GradientTable
from .image import load_nifti, save_like
from .models import dki as dki_m
from .models import fwdti, noddi
from .models.dti import fit_tensor
from .provenance import write_provenance

ALL_MODELS = ("dti", "dki", "fwdti", "noddi")


def _stem(path: Path) -> str:
    for ext in (".nii.gz", ".nii"):
        if path.name.endswith(ext):
            return path.name[: -len(ext)]
    return path.stem


def shells_of(bvals, b0_threshold: float = 50.0) -> np.ndarray:
    b = np.asarray(bvals, float)
    return np.unique(np.round(b[b > b0_threshold], -2))


def plan(bvals, models=ALL_MODELS) -> dict:
    """Which requested models run, with which volumes, and why others are skipped."""
    b = np.asarray(bvals, float)
    sh = shells_of(b)
    out = {"shells": sh.tolist(), "run": {}, "skipped": {}}
    for m in models:
        if m == "dti":
            if ((b > 50) & (b <= 1500)).sum() >= 6:
                out["run"]["dti"] = {"max_b": 1500.0}
            elif (b > 50).sum() >= 6:
                out["run"]["dti"] = {"max_b": float(sh.min()) + 100, "note": "no shell ≤ 1500: lowest shell used"}
            else:
                out["skipped"]["dti"] = "fewer than 6 diffusion-weighted volumes"
        elif m == "dki":
            use = sh[sh <= 3000]
            if len(use) >= 2 and use.max() >= 1500 and ((b > 50) & (b <= 3000)).sum() >= 15:
                out["run"]["dki"] = {"max_b": 3000.0}
            else:
                out["skipped"]["dki"] = (f"needs ≥ 2 non-zero shells up to ≥ 1500 s/mm² (has {sh.tolist()}); "
                                         "kurtosis is not estimable from single-shell data")
        elif m == "fwdti":
            use = sh[sh <= 2000]
            if len(use) >= 2:
                out["run"]["fwdti"] = {"max_b": 2000.0, "method": "multi-shell (Hoy 2014)"}
            elif len(sh[sh <= 3000]) >= 2:  # e.g. b = 1000 + 2500: two shells beat the ill-posed single-shell fit
                out["run"]["fwdti"] = {"max_b": 3000.0, "method": "multi-shell (Hoy 2014), shells up to 3000",
                                       "note": "the tensor model is stretched above b ≈ 2000"}
            elif len(use) == 1:
                out["run"]["fwdti"] = {"max_b": 2000.0, "method": "single-shell (Pasternak 2009, experimental)"}
            else:
                out["skipped"]["fwdti"] = "no shell at or below 2000 s/mm²"
        elif m == "noddi":
            use = sh[sh <= 3000]
            if len(use) >= 2:
                out["run"]["noddi"] = {"max_b": 3000.0}
            else:
                out["skipped"]["noddi"] = (f"needs ≥ 2 non-zero shells (has {sh.tolist()}); NODDI's neurite density "
                                           "and dispersion are not separable with one shell")
        else:
            raise ValueError(f"unknown model {m!r}; choose from {ALL_MODELS}")
    return out


PREFIX = {"DTI": "dti", "DKI": "dki", "FW": "fwdti", "NODDI": "noddi"}     # map name → model


def keep_earlier_models(report: dict, outputs: dict, path: Path, dwi: Path) -> None:
    """Adds the models an earlier run fitted to the same series and this one did not: a run with only
    the tensor must not make the DKI and NODDI maps in the folder disappear from the record. Maps older
    than the series belong to an earlier preprocessing and are left out."""
    try:
        old = json.loads(path.read_text(encoding="utf-8"))
        made = Path(dwi).stat().st_mtime
    except (OSError, ValueError):
        return
    fitted_now, run_old = set(report["plan"]["run"]), (old.get("plan") or {}).get("run", {})
    for name, val in (old.get("maps") or {}).items():
        f = path.with_name(path.name.replace("_micro.json", f"_{name}.nii.gz"))
        model = PREFIX.get(name.split("_")[0])
        if model in fitted_now or model not in run_old or not f.exists() or f.stat().st_mtime < made:
            continue
        report["maps"][name], outputs[name] = val, str(f)
        report["plan"]["run"][model] = run_old[model]
        report["plan"]["skipped"].pop(model, None)
    for k, v in old.items():
        report.setdefault(k, v)


def run_micro(dwi, out_dir, *, bval=None, bvec=None, mask=None, models=ALL_MODELS, chunk: int = 20000,
              dki_repair: bool = True, log=print) -> dict:
    dwi, out = Path(dwi), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    img = load_nifti(dwi)
    stem = _stem(dwi)
    grad = GradientTable.from_fsl(Path(bval) if bval else dwi.with_name(stem + ".bval"),
                                  Path(bvec) if bvec else dwi.with_name(stem + ".bvec"), img.affine)
    b, g = np.asarray(grad.bvals, float), np.asarray(grad.bvecs, float)
    data = img.get_data()
    if mask is None:
        mask = brain_mask(data[..., ~grad.is_b0].mean(-1))
    elif not isinstance(mask, np.ndarray):
        mask = np.asarray(load_nifti(mask).get_data()) > 0
    mask = mask.astype(bool)
    p = plan(b, models)
    for m, why in p["skipped"].items():
        log(f"[INFO] {m.upper()} skipped: {why}")
    idx = np.flatnonzero(mask.ravel())
    flat = data.reshape(-1, data.shape[-1])
    s0 = flat[idx][:, grad.is_b0].mean(1).astype(np.float64) if grad.is_b0.any() else flat[idx].max(1).astype(np.float64)
    shape = mask.shape
    maps: dict = {}
    timings: dict = {}

    extra_report = {}

    def put(name, values, outside=0.0):
        v = np.full(mask.size, outside, np.float32) if outside else np.zeros(mask.size, np.float32)
        v[idx] = values
        maps[name] = v.reshape(shape)

    # DTI (also gives the principal direction for NODDI and the white-matter mask for summaries)
    t = time.time()
    if (b > 50).sum() < 6:
        raise ValueError("fewer than 6 diffusion-weighted volumes: no model can be fitted")
    dti_max_b = 1500.0 if ((b > 50) & (b <= 1500)).sum() >= 6 else float(shells_of(b).min()) + 100
    dfit = fit_tensor(data, b, g, mask, max_b=dti_max_b)
    if "dti" in p["run"]:
        for k in ("fa", "md", "ad", "rd"):
            maps[f"DTI_{k.upper()}"] = getattr(dfit, k).astype(np.float32)
    timings["dti_s"] = round(time.time() - t, 1)
    v1 = dfit.v1.reshape(-1, 3)[idx]

    if "dki" in p["run"]:
        t = time.time()
        log("── DKI")
        sel = b <= 3000
        res = {k: np.zeros(len(idx)) for k in ("MK", "AK", "RK", "MKT", "KFA")}
        bad, repaired = np.zeros(len(idx), bool), np.zeros(len(idx), bool)
        for st in range(0, len(idx), chunk):
            sl = slice(st, st + chunk)
            fit = dki_m.fit_dki(flat[idx[sl]][:, sel], b[sel], g[sel])
            if dki_repair:
                fit, bad[sl], repaired[sl] = dki_m.repair_b0(flat[idx[sl]][:, sel], b[sel], g[sel], fit)
            else:
                bad[sl] = dki_m.implausible(fit)
            for k, v in fit.maps().items():
                res[k][sl] = v
        for k, v in res.items():
            put(f"DKI_{k}", v)
        fa, md = dfit.fa.ravel()[idx], dfit.md.ravel()[idx]
        pct = lambda v, s: round(100 * float(v[s].mean()), 2) if s.any() else None  # noqa: E731
        p["run"]["dki"]["repair"] = dict(
            {"on": bool(dki_repair), "voxels": len(idx), "implausible": int(bad.sum()), "repaired": int(repaired.sum())},
            **{f"{n}_{t}_percent": pct(v, s) for n, v in (("implausible", bad), ("repaired", repaired))
               for t, s in (("brain", np.ones(len(idx), bool)), ("white_matter", fa > 0.4),
                            ("low_FA_tissue", (fa < 0.2) & (md < 1.1e-3)))})
        log(f"  implausible kurtosis (negative) in {bad.sum()} voxels ({100 * bad.mean():.1f}% of the brain); "
            + (f"repaired: {repaired.sum()}" if dki_repair else "repair is off: values set to the nearest possible one"))
        repaired_mask = np.zeros(mask.size, np.uint8)
        repaired_mask[idx] = repaired
        timings["dki_s"] = round(time.time() - t, 1)

    if "fwdti" in p["run"]:
        t = time.time()
        log(f"── free-water DTI ({p['run']['fwdti']['method']})")
        sel = b <= p["run"]["fwdti"]["max_b"]
        if p["run"]["fwdti"]["method"].startswith("multi"):
            fv, fa, md = (np.zeros(len(idx)) for _ in range(3))
            for st in range(0, len(idx), chunk):
                sl = slice(st, st + chunk)
                fit = fwdti.fit_fw_multishell(flat[idx[sl]][:, sel].astype(np.float64), b[sel], g[sel], s0[sl])
                fv[sl], fa[sl], md[sl] = fit.f, fit.fa, fit.md
        else:
            fmap, tt = fwdti.fit_fw_singleshell(data[..., sel], mask, b[sel], g[sel],
                                                np.where(mask, data[..., grad.is_b0].mean(-1), 0), log=log)
            tflat = tt.reshape(-1, 6)[idx].astype(np.float64)
            ev, _ = fwdti._eig(tflat)
            fv = fmap.ravel()[idx]
            fit = fwdti.FWFit(f=fv, tensor=tflat, evals=np.maximum(ev, 0), evecs=None)
            fa, md = fit.fa, fit.md
        # where the voxel is (almost) all free water the tissue tensor is undefined: no value (NaN),
        # not FA ≈ 0.8 or a negative MD (AOMIC-PIOP2 ventricles); tract profiles skip NaN voxels
        no_tissue = fv > FW_NO_TISSUE
        fa = np.where(no_tissue, np.nan, fa)
        md = np.where(no_tissue, np.nan, md)
        put("FW_F", fv)
        put("FW_FA", fa)
        single = not p["run"]["fwdti"]["method"].startswith("multi")
        if single:
            # with one shell the tissue diffusivity is not measured: the fit keeps it close to its
            # prior (PIOP2: FW-corrected MD 0.656e-3 in white and in grey matter alike), so no map
            # is written (Golub, Neto Henriques & Gouveia, MRM 2021)
            extra_report.setdefault("notes", []).append(
                "free-water-corrected MD is not written for single-shell data: the tissue diffusivity is not "
                "identifiable from one b-value and stays at the fit's prior (Golub et al., MRM 2021). FW_F and FW_FA "
                "are experimental (prior-dependent).")
            log("  FW-corrected MD not written (single shell: tissue diffusivity not identifiable)")
        else:
            put("FW_MD", md)
        extra_report["fwdti_no_tissue_voxels"] = int(no_tissue.sum())
        timings["fwdti_s"] = round(time.time() - t, 1)

    if "noddi" in p["run"]:
        t = time.time()
        log("── NODDI (Watson; grid search with closed-form isotropic fraction)")
        sel = b <= 3000
        bs = shells_of(b[sel])
        odi_all = np.unique(np.r_[np.linspace(0.02, 0.98, 25), np.linspace(0.01, 0.99, 99)])
        tables = noddi.WatsonTables.build(bs, noddi.kappa_from_odi(odi_all))
        nd, od, fi = (np.zeros(len(idx)) for _ in range(3))
        step = 4000
        for st in range(0, len(idx), step):
            sl = slice(st, st + step)
            fit = noddi.fit_noddi(flat[idx[sl]][:, sel].astype(np.float64), b[sel], g[sel], s0[sl], v1[sl],
                                  tables=tables, chunk=150)
            nd[sl], od[sl], fi[sl] = fit.ndi, fit.odi, fit.fiso
            if st == 0 or (st // step) % 10 == 0:
                log(f"  NODDI {min(len(idx), st + step)} / {len(idx)} voxels ({time.time() - t:.0f} s)")
        put("NODDI_NDI", nd)
        put("NODDI_ODI", od)
        put("NODDI_FISO", fi)
        timings["noddi_s"] = round(time.time() - t, 1)

    outputs = {}
    for name, arr in maps.items():
        path = out / f"{stem}_{name}.nii.gz"
        save_like(np.asarray(arr, np.float32), img, path)
        outputs[name] = str(path)
    if "dki" in p["run"]:           # "mask" in the name: not taken for a measure by the tables
        f = out / f"{stem}_DKI_repaired_mask.nii.gz"
        save_like(repaired_mask.reshape(shape), img, f)
        outputs["DKI_repaired_mask"] = str(f)
    wm = mask & (dfit.fa > 0.4)
    gm_like = mask & (dfit.fa < 0.2) & (dfit.md < 1.1e-3)
    summ = {name: {"WM_median": round(float(np.nanmedian(arr[wm])), 5) if wm.any() else None,
                   "low_FA_tissue_median": round(float(np.nanmedian(arr[gm_like])), 5) if gm_like.any() else None}
            for name, arr in maps.items()}
    report = {"dwi": str(dwi), "plan": json.loads(json.dumps(p)), "maps": summ, "timings": timings,
              "total_minutes": round((time.time() - t_all) / 60, 2),
              "conventions": "diffusivities in mm²/s; kurtosis dimensionless (clipped to [0, 3]); fractions 0–1",
              "white_matter_definition": "DTI FA > 0.4 (b ≤ 1500)", "low_FA_tissue_definition": "FA < 0.2 and MD < 1.1e-3",
              **extra_report}
    first = next(iter(outputs.values()))
    keep_earlier_models(report, outputs, out / f"{stem}_micro.json", dwi)
    (out / f"{stem}_micro.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    outputs["report"] = str(out / f"{stem}_micro.json")
    cites = ["dti", "dti_wls"]
    if "dki" in p["run"]:
        cites += ["dki", "dki_tabesh", "mkt", "kfa"] + (["mk_curve"] if dki_repair else [])
    if "fwdti" in p["run"]:
        cites += ["fwdti"] + (["fwdti_multishell"] if p["run"]["fwdti"]["method"].startswith("multi") else [])
    if "noddi" in p["run"]:
        cites += ["noddi", "amico"]
    write_provenance(first, "microstructure", [str(dwi)], {"plan": p}, cites, {"timings": timings})
    log(f"microstructure maps: {', '.join(maps)} ({report['total_minutes']} min)")
    return {"report": report, "outputs": outputs}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="dmri-micro", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__.split("\n\n", 1)[1])
    ap.add_argument("dwi", help="preprocessed diffusion series (.nii.gz with .bval/.bvec)")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--bval")
    ap.add_argument("--bvec")
    ap.add_argument("--mask", help="brain mask (default: computed)")
    ap.add_argument("--models", default=",".join(ALL_MODELS), help="comma list of " + ", ".join(ALL_MODELS))
    ap.add_argument("--no-dki-repair", action="store_true",
                    help="do not repair voxels with impossible (negative) kurtosis; they are clipped to 0 instead")
    ap.add_argument("--threads", type=int, default=None,
                   help="CPU cores to use (default: all; or set DMRIPLAT_THREADS)")
    ap.add_argument("--device", choices=["auto", "cpu", "mps", "cuda", "torch-cpu"], default=None,
                   help="compute device: auto (default: Apple GPU or NVIDIA GPU if present, else CPU), "
                        "cpu, mps (Apple GPU), cuda (NVIDIA), torch-cpu; or set DMRIPLAT_DEVICE")
    a = ap.parse_args(argv)
    from . import accel
    accel.set_device(a.device)
    accel.set_threads(a.threads)
    try:
        run_micro(a.dwi, a.out, bval=a.bval, bvec=a.bvec, mask=a.mask, dki_repair=not a.no_dki_repair,
                  models=tuple(m.strip().lower() for m in a.models.split(",") if m.strip()))
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

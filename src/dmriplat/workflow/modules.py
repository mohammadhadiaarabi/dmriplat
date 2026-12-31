"""The workflow modules. Each wraps an existing dmriplat step; the step records they write are
the same as dmri-preproc's, so the QA report and the GUI read workflow runs unchanged."""

from __future__ import annotations

import gc
import json
import time
import re
import shutil
from pathlib import Path

import numpy as np

from .engine import Param, module

MICRO_MODELS = ("dti", "dki", "fwdti", "noddi")
from ..parcellation import CORTICAL as _VOL_ATLASES, SUBCORTICAL, CEREBELLAR

ATLASES = ("dk-t1",) + tuple(_VOL_ATLASES)     # dk-t1: the subject's own Desikan-Killiany (BrainChop, needs a T1)


def _stem(p) -> str:
    n = Path(p).name
    return n[:-7] if n.endswith(".nii.gz") else Path(p).stem


def _stage(ctx, name: str) -> Path:
    """A new file in work/ for the current series, with its gradients and sidecar beside it."""
    p = ctx.work / f"{name}.nii.gz"
    for ext, key in ((".bval", "bval"), (".bvec", "bvec"), (".json", "sidecar")):
        if ctx.has(key):
            shutil.copyfile(ctx.art[key], str(ctx.work / name) + ext)
    return p


def _peaks(ctx, source: str) -> dict:
    found = {k[6:]: ctx.art[k] for k in ("peaks.csd", "peaks.gqi") if ctx.has(k)}
    if source != "all":
        found = {k: v for k, v in found.items() if k == source}
    if not found:
        raise ValueError(f"no {source if source != 'all' else ''} peaks: add fod.msmt_csd or odf.gqi earlier")
    return found


# ----------------------------------------------------------------------------- input
@module("import", "input", "import and checks", requires=("dwi",), provides=("bval", "bvec", "n_shells"),
        optional=("sidecar",), cache=False,
        params={"fix_gradients": Param(False, "apply the gradient-orientation fix if the check finds a flip")})
def m_import(ctx, fix_gradients):
    """Reads the series, checks gradients (orientation, shells), sidecar and values."""
    from ..importer import import_dwi
    s = ctx.settings
    imp = import_dwi(ctx.art["dwi"], bval=ctx.art.get("bval"), bvec=ctx.art.get("bvec"), sidecar=ctx.art.get("sidecar"),
                     pe_dir=s.get("pe_dir"), readout_time=s.get("readout_time"), fix_gradients=fix_gradients)
    paths = imp.save(ctx.work / "import")
    ctx.steps["import"] = {"report": paths["report"], "ok": imp.ok}
    ctx.objects["import"] = imp
    if not imp.ok:
        raise ValueError("the input failed its checks; see " + paths["report"])
    b = np.loadtxt(paths["bval"]).ravel()
    n = len(np.unique(np.round(b[b > 50], -2)))
    if not ctx.has("sidecar"):
        side = Path(str(ctx.art["dwi"]).replace(".nii.gz", ".json").replace(".nii", ".json"))
        if side.exists():
            ctx.art["sidecar"] = str(side)
    ctx.art.setdefault("source_dwi", str(ctx.art["dwi"]))
    return {"bval": paths["bval"], "bvec": paths["bvec"], "n_shells": n}


# ----------------------------------------------------------------------------- preprocessing
@module("denoise.mppca", "preprocessing", "MP-PCA denoising", requires=("dwi",), provides=("dwi", "noise"), stage="pre",
        params={})
def m_denoise(ctx):
    """Marchenko–Pastur PCA denoising (Veraart 2016) with a noise map."""
    from ..cli_preproc import denoise_main
    target = _stage(ctx, "dwi_den")
    denoise_main([str(ctx.art["dwi"]), str(target), "--noise", str(ctx.work / "noise.nii.gz"),
                  "--residual", str(ctx.work / "denoise_residual.nii.gz")])
    ctx.steps["denoise"] = {"output": str(target), "noise": str(ctx.work / "noise.nii.gz"),
                            "residual": str(ctx.work / "denoise_residual.nii.gz"), "input": str(ctx.art["dwi"])}
    return {"dwi": str(target), "noise": str(ctx.work / "noise.nii.gz")}


@module("gibbs.subvoxel", "preprocessing", "Gibbs ringing removal", requires=("dwi",), provides=("dwi",), stage="pre",
        params={"mode": Param("auto", "auto: skip when the sidecar reports partial Fourier", ("auto", "on"))})
def m_gibbs(ctx, mode):
    """Local sub-voxel shifts (Kellner 2016)."""
    from ..cli_preproc import degibbs_main
    from ..sidecar import partial_fourier
    side = ctx.art.get("sidecar")
    meta = json.loads(Path(side).read_text(encoding="utf-8")) if side else {}
    pf = partial_fourier(meta.get("PartialFourier"))
    if mode == "auto" and pf is not None and pf < 1:
        ctx.steps["degibbs"] = {"skipped": f"partial Fourier ({pf}) reported in the sidecar"}
        return {}
    target = _stage(ctx, "dwi_dg")
    degibbs_main([str(ctx.art["dwi"]), str(target)] + (["--json", str(side)] if side else []))
    ctx.steps["degibbs"] = {"output": str(target), "input": str(ctx.art["dwi"])}
    return {"dwi": str(target)}


@module("intensity.slices", "preprocessing", "odd/even slice intensity (interleaved acquisitions)", requires=("dwi",),
        provides=("dwi",), stage="pre",
        params={"mode": Param("auto", "auto: correct when odd and even slices differ by more than 1% all along the head", ("auto", "on", "off"))})
def m_slices(ctx, mode):
    """Odd/even slice offsets of each shell removed before motion correction (see preproc/slices.py)."""
    from ..preproc import slices as sl
    if mode == "off":
        return {}
    target = _stage(ctx, "dwi_sl")
    rep = sl.run(ctx.art["dwi"], target, bval_path=ctx.art.get("bval"), sidecar=ctx.art.get("sidecar"), mode=mode, log=ctx.log)
    ctx.steps["slice_intensity"] = {k: v for k, v in rep.items() if k != "per_volume_percent"}
    return {"dwi": str(target)} if rep["applied"] else {}


def _sdc_reverse_or_synb0(ctx, reverse, t1, t1_method="synb0"):
    from ..sdc import run_sdc
    s = ctx.settings
    res = run_sdc(ctx.art["dwi"], reverse, ctx.work / "sdc", t1=t1, models_directory=s.get("models_directory"),
                  main_bval=ctx.art.get("bval"), main_bvec=ctx.art.get("bvec"), main_json=ctx.art.get("sidecar"),
                  main_pe=s.get("pe_dir"), main_readout=s.get("readout_time"), reverse_pe=s.get("reverse_pe"),
                  reverse_readout=s.get("reverse_readout_time"), t1_method=t1_method, log=ctx.log)
    ctx.steps["sdc"] = {"report": res.outputs["report"], **{k: str(v) for k, v in res.outputs.items()}}
    f = res.outputs.get("field_hz")
    if f is None:
        ctx.log("note: readout time unknown, field not in Hz; eddy will run without it")
        return {}
    return {"field_hz": str(f)}


@module("distortion.reverse", "preprocessing", "distortion correction (reverse phase-encoded scan)",
        requires=("dwi", "reverse"), provides=("field_hz",), stage="pre")
def m_sdc_reverse(ctx):
    """Field from a pair of opposite phase-encoded b0 images (topup-like)."""
    return _sdc_reverse_or_synb0(ctx, ctx.art["reverse"], None)


@module("distortion.fieldmap", "preprocessing", "distortion correction (B0 field map)",
        requires=("dwi", "fieldmap"), optional=("fieldmap_magnitude", "t1"), provides=("field_hz",), stage="pre")
def m_sdc_fieldmap(ctx):
    """BIDS phasediff / phase1+2 / fieldmap; unwrapped, registered via its magnitude, sign from the images."""
    from ..fieldmap import run_fieldmap
    fpath = Path(ctx.art["fieldmap"])
    files, kind = [fpath], None
    if "phase1" in fpath.name:
        files.append(fpath.with_name(fpath.name.replace("phase1", "phase2")))
        kind = "phase"
    elif "phasediff" in fpath.name:
        kind = "phasediff"
    mag = ctx.art.get("fieldmap_magnitude")
    if mag is None:
        for pat in ("magnitude1", "magnitude"):
            c = fpath.with_name(re.sub(r"(phasediff|phase1|fieldmap)", pat, fpath.name))
            if c.exists():
                mag = str(c)
                break
    r = run_fieldmap(ctx.art["dwi"], {"files": files, "magnitude": mag, "kind": kind}, ctx.work / "sdc",
                     bval=ctx.art.get("bval"), sidecar=ctx.art.get("sidecar"), pe_dir=ctx.settings.get("pe_dir"),
                     readout_time=ctx.settings.get("readout_time"), t1=ctx.art.get("t1"), log=ctx.log)
    rep = r.pop("report_data")
    if rep.get("warning"):
        ctx.log(f"[WARNING] {rep['warning']}")
    ctx.steps["sdc"] = {**r, "route": "fieldmap"}
    return {"field_hz": r["field_hz"]}


@module("distortion.t1", "preprocessing", "distortion correction (T1 registration; experimental)",
        requires=("dwi", "t1"), provides=("field_hz",), stage="pre")
def m_sdc_t1(ctx):
    """The b0 registered to the subject's T1 along the phase-encoding axis (fieldmap-less; no models)."""
    return _sdc_reverse_or_synb0(ctx, None, ctx.art["t1"], "register")


@module("distortion.synb0", "preprocessing", "distortion correction (T1, Synb0-DisCo; experimental)",
        requires=("dwi", "t1"), provides=("field_hz",), stage="pre")
def m_sdc_synb0(ctx):
    """Synthetic undistorted b0 from the T1 (needs: dmri-models install synb0)."""
    from ..synb0.models import installed
    if not installed(Path(ctx.settings["models_directory"]) if ctx.settings.get("models_directory") else None):
        raise ValueError("distortion.synb0 needs the Synb0 models: dmri-models install synb0")
    return _sdc_reverse_or_synb0(ctx, None, ctx.art["t1"], "synb0")


@module("distortion.auto", "preprocessing", "distortion correction (best available)", requires=("dwi",),
        optional=("reverse", "fieldmap", "fieldmap_magnitude", "t1"), provides=("field_hz",), stage="pre")
def m_sdc_auto(ctx):
    """Reverse scan if given, else field map, else T1 (Synb0, if installed), else nothing (with a warning)."""
    if ctx.has("reverse"):
        return m_sdc_reverse(ctx)
    if ctx.has("fieldmap"):
        return m_sdc_fieldmap(ctx)
    if ctx.has("t1"):
        from ..synb0.models import installed
        if installed(Path(ctx.settings["models_directory"]) if ctx.settings.get("models_directory") else None):
            return m_sdc_synb0(ctx)
        msg = "no reverse scan or field map, and the Synb0 models are not installed (dmri-models install synb0)"
    else:
        msg = "no reverse phase-encoded scan, field map or T1"
    ctx.log(f"[WARNING] susceptibility distortion is NOT corrected: {msg}")
    ctx.steps["sdc"] = {"skipped": msg, "warning": True}
    return {}


@module("eddy", "preprocessing", "eddy currents, motion, outliers", requires=("dwi", "bval", "bvec"),
        optional=("field_hz", "sidecar"), provides=("dwi", "bval", "bvec"), stage="pre",
        params={"model": Param("linear", "eddy-current field model", ("linear", "quadratic")),
                "iterations": Param(5, "registration / prediction iterations", kind="int"),
                "replace_outliers": Param(True, "replace slice dropouts by the prediction")})
def m_eddy(ctx, model, iterations, replace_outliers):
    """Motion, eddy currents, slice outliers and signal drift against a leave-one-out prediction (GP-like),
    with the susceptibility field in the same resampling."""
    from ..eddy_workflow import run_eddy
    s = ctx.settings
    res = run_eddy(ctx.art["dwi"], ctx.work / "eddy", bval=ctx.art["bval"], bvec=ctx.art["bvec"],
                   sidecar=ctx.art.get("sidecar"), pe_dir=s.get("pe_dir"), readout_time=s.get("readout_time"),
                   field_hz=ctx.art.get("field_hz"), order=model, iterations=iterations,
                   replace_outliers=replace_outliers, log=ctx.log)
    ctx.steps["eddy"] = res["outputs"]
    o = res["outputs"]
    return {"dwi": str(o["dwi"]), "bval": str(o["bval"]), "bvec": str(o["bvec"])}


@module("bias.n4", "preprocessing", "bias-field correction", requires=("dwi", "bval"), provides=("dwi",), stage="pre")
def m_bias(ctx):
    """N4-style bias field from the mean b0, applied to every volume."""
    from ..cli_preproc import biascorrect_main
    target = _stage(ctx, "dwi_bias")
    biascorrect_main([str(ctx.art["dwi"]), str(target), "--bval", str(ctx.art["bval"]),
                      "--field", str(ctx.work / "biasfield.nii.gz")])
    ctx.steps["bias"] = {"output": str(target), "field": str(ctx.work / "biasfield.nii.gz")}
    return {"dwi": str(target)}


@module("finalize", "preprocessing", "write the preprocessed series", requires=("dwi", "bval", "bvec"),
        provides=("preprocessed",), cache=False)
def m_finalize(ctx):
    """Copies the current series to PREPROCESSED/<subject>_preproc.* (inserted automatically before the
    first analysis step). With no preprocessing steps before it, the input is taken as already preprocessed."""
    final = ctx.out / "PREPROCESSED"
    final.mkdir(exist_ok=True)
    stem = _stem(ctx.art.get("source_dwi", ctx.art["dwi"]))
    stem = stem[: -len("_preproc")] if stem.endswith("_preproc") else stem   # input already a *_preproc series
    cur = Path(ctx.art["dwi"])
    dst = final / f"{stem}_preproc.nii.gz"
    if cur.resolve() != dst.resolve():
        shutil.copyfile(cur, dst)
        shutil.copyfile(ctx.art["bval"], final / f"{stem}_preproc.bval")
        shutil.copyfile(ctx.art["bvec"], final / f"{stem}_preproc.bvec")
        prov = cur.with_name(_stem(cur) + "_provenance.json")
        if prov.exists():
            shutil.copyfile(prov, final / f"{stem}_preproc_provenance.json")
    if not any(k in ctx.steps for k in ("eddy", "denoise", "degibbs")):
        ctx.log("[INFO] no preprocessing steps in this workflow: the input is taken as already preprocessed")
    return {"preprocessed": str(dst), "dwi": str(dst)}


# ----------------------------------------------------------------------------- models
@module("tensor", "model", "tensor fit", requires=("preprocessed",), provides=("mask", "fa", "md"), cache=False,
        stage="post", params={"max_b": Param(1500.0, "highest b-value used for the tensor (s/mm²)", kind="float")})
def m_tensor(ctx, max_b):
    """Iteratively reweighted linear least squares tensor with FA, MD, AD, RD, colour FA and a brain mask."""
    from ..tensor_workflow import run_tensor
    t = run_tensor(ctx.art["preprocessed"], ctx.out / "TENSOR", max_b=max_b)
    ctx.steps["tensor"] = {k: str(v) for k, v in t["outputs"].items()}
    ctx.objects["fit"] = t["fit"]
    o = t["outputs"]
    return {"mask": str(o["mask"]), "fa": str(o["FA"]), "md": str(o["MD"])}


@module("micro", "model", "microstructure maps", requires=("preprocessed", "mask"), stage="post",
        provides=("micro",),
        params={"models": Param(["dti", "fwdti"], "models to fit", MICRO_MODELS, kind="list"),
                "dki_repair": Param(True, "repair voxels with impossible (negative) kurtosis (after Zhang 2019)")})
def m_micro(ctx, models, dki_repair):
    """DTI, DKI, free-water DTI and NODDI (models that need two shells are skipped with a reason)."""
    import nibabel as nib
    from ..micro_workflow import run_micro
    mask = np.asarray(nib.load(ctx.art["mask"]).dataobj) > 0
    r = run_micro(ctx.art["preprocessed"], ctx.out / "MICRO", mask=mask, models=tuple(models), dki_repair=dki_repair,
                  log=ctx.log)
    ctx.steps["micro"] = {"dir": str(ctx.out / "MICRO"), **{k: str(v) for k, v in r["outputs"].items()}}
    return {"micro": str(ctx.out / "MICRO")}


@module("fod.msmt_csd", "model", "fibre orientations (multi-tissue CSD)", requires=("preprocessed", "mask"),
        provides=("wmfod", "gm", "csf", "peaks.csd"), stage="post",
        params={"lmax": Param(8, "spherical-harmonic order of the WM FOD", (4, 6, 8, 10), kind="int"),
                "peaks": Param(3, "peaks per voxel", kind="int")})
def m_csd(ctx, lmax, peaks):
    """Unsupervised 3-tissue responses, then multi-shell multi-tissue CSD (2-tissue on single-shell data)."""
    import nibabel as nib
    from ..fod_workflow import run_fod
    mask = np.asarray(nib.load(ctx.art["mask"]).dataobj) > 0
    r = run_fod(ctx.art["preprocessed"], ctx.out / "FOD", mask=mask, lmax=lmax, n_peaks=peaks, log=ctx.log)
    o = {k: (str(v) if v is not None else None) for k, v in r["outputs"].items()}
    ctx.steps["fod"] = o
    return {"wmfod": o["wmfod"], "gm": o.get("gm"), "csf": o["csf"], "peaks.csd": o["peaks"]}


@module("odf.gqi", "model", "fibre orientations (GQI)", requires=("preprocessed", "mask"),
        provides=("peaks.gqi", "qa"), stage="post",
        params={"length_ratio": Param(1.25, "diffusion sampling length ratio", kind="float"),
                "peaks": Param(5, "peaks per voxel", kind="int")})
def m_gqi(ctx, length_ratio, peaks):
    """Generalised q-sampling imaging (Yeh 2010): ODFs, QA, peaks."""
    import nibabel as nib
    from ..gqi_workflow import run_gqi
    mask = np.asarray(nib.load(ctx.art["mask"]).dataobj) > 0
    r = run_gqi(ctx.art["preprocessed"], ctx.out / "GQI", mask=mask, length_ratio=length_ratio, n_peaks=peaks)
    o = {k: str(v) for k, v in r["outputs"].items()}
    ctx.steps["gqi"] = o
    return {"peaks.gqi": o["peaks"], "qa": o["qa"]}


# ----------------------------------------------------------------------------- tractography
@module("track.deterministic", "tractography", "whole-brain tractography (deterministic)",
        requires=("peaks.csd|peaks.gqi", "mask"), provides=("tractogram",), stage="post",
        params={"source": Param("all", "which peaks", ("all", "csd", "gqi")),
                "streamlines": Param(100000, "number of streamlines", kind="int"),
                "angle": Param(60.0, "maximum turning angle per step (°)", kind="float"),
                "step": Param(0.5, "step size (voxels)", kind="float"),
                "threshold_otsu": Param(0.6, "stopping threshold as a fraction of the Otsu threshold", kind="float"),
                "min_length": Param(30.0, "shortest streamline kept (mm)", kind="float"),
                "max_length": Param(300.0, "longest streamline kept (mm)", kind="float")})
def m_track(ctx, source, streamlines, angle, step, threshold_otsu, min_length, max_length):
    """Peak-following tractography (Yeh 2013), seeded in the mask; seed batches in parallel processes."""
    import nibabel as nib
    from ..image import load_nifti
    from ..tracking import TrackingParams, save_streamlines, track
    brain = np.asarray(nib.load(ctx.art["mask"]).dataobj) > 0
    d = ctx.out / "TRACTOGRAPHY"
    d.mkdir(exist_ok=True)
    stem = _stem(ctx.art.get("source_dwi", ctx.art["preprocessed"]))
    rec, first = {}, None
    for name, pf in _peaks(ctx, source).items():
        im = load_nifti(pf)
        pk = im.get_data()
        vec = pk.reshape(pk.shape[:3] + (-1, 3))
        met = np.linalg.norm(np.nan_to_num(vec), axis=-1)
        res = track(vec, met, brain, im.affine, TrackingParams(
            n_tracts=streamlines, angle_deg=angle, step_vox=step, otsu_scale=threshold_otsu,
            min_length_mm=min_length, max_length_mm=max_length), log=ctx.log)
        p = d / f"{stem}_{name}.tck"
        save_streamlines(res.streamlines, p)
        (d / f"{stem}_{name}.json").write_text(json.dumps(res.stats, indent=2) + "\n", encoding="utf-8")
        rec[name] = {"tck": str(p), "stats": res.stats}
        first = first or str(p)
    ctx.steps["tracking"] = rec
    return {"tractogram": first}


# ----------------------------------------------------------------------------- bundles
@module("bundles.tractseg", "bundles", "TractSeg 72-bundle segmentation", requires=("peaks.csd|peaks.gqi", "fa"),
        optional=("wmfod",), provides=("tractseg",), stage="post",
        params={"source": Param("all", "which peaks", ("all", "csd", "gqi"))})
def m_tractseg(ctx, source):
    """Wasserthal 2018 U-Net on peaks (CSD: unthresholded FOD peaks, as in training)."""
    from ..tractseg.pipeline import run_tractseg
    rec = {}
    for name, pf in _peaks(ctx, source).items():
        src, is_fod = (ctx.art["wmfod"], True) if name == "csd" and ctx.has("wmfod") else (pf, False)
        d = ctx.out / "TRACTSEG" / name
        r = run_tractseg(src, ctx.art["fa"], d, models_directory=ctx.settings.get("tractseg_models"), fod=is_fod, log=ctx.log)
        rec[name] = {"segmentation": str(d / "bundle_segmentations.nii.gz"), "report": str(d / "tractseg.json"),
                     "empty_bundles": r.report["empty_bundles"]}
        del r
        gc.collect()
    ctx.steps["tractseg"] = rec
    return {"tractseg": str(ctx.out / "TRACTSEG")}


@module("bundles.autotrack", "bundles", "AutoTrack atlas-guided bundles", requires=("peaks.csd|peaks.gqi", "fa", "mask"),
        optional=("qa", "md"), provides=("autotrack",), stage="post",
        params={"source": Param("all", "which peaks", ("all", "csd", "gqi")),
                "tracts": Param("", "comma list of bundle names (empty: AutoTrack's default set; 'all': every bundle)"),
                "workers": Param(0, "bundles at the same time (0: from cores and free memory)", kind="int"),
                "max_seconds": Param(300.0, "time limit per bundle (s)", kind="float"),
                "tolerances": Param([22.0, 26.0, 30.0], "Hausdorff tolerances tried (mm)", kind="list")})
def m_autotrack(ctx, source, tracts, workers, max_seconds, tolerances):
    """After DSI Studio's AutoTrack (Yeh 2022): atlas registration, tracking, recognition, pruning."""
    from ..autotrack import DEFAULT_TRACKS, AutoTrackParams, run_autotrack
    from ..autotrack_models import model_paths
    mp = model_paths(ctx.settings.get("autotrack_models"))
    reg_img = ctx.art.get("qa") or ctx.art["fa"]
    maps = {"FA": ctx.art["fa"], "MD": ctx.art["md"]} if ctx.has("md") else {"FA": ctx.art["fa"]}
    if ctx.has("qa"):
        maps["QA"] = ctx.art["qa"]
    prm = AutoTrackParams(tolerances=tuple(float(x) for x in tolerances), max_seconds=max_seconds)
    rec = {}
    for name, pf in _peaks(ctx, source).items():
        d = ctx.out / "AUTOTRACK" / name
        r = run_autotrack(pf, reg_img, d, atlas_path=mp["atlas"], template_path=mp["template"],
                          tracts=("" if tracts == "all" else (tracts or DEFAULT_TRACKS)), mask_path=ctx.art["mask"],
                          params=prm, maps=maps, log=ctx.log, workers=workers or None)
        rec[name] = {"dir": str(d), "stats": str(d / "autotrack_stats.tsv"), "registration": r["summary"]["registration"]}
    ctx.steps["autotrack"] = rec
    return {"autotrack": str(ctx.out / "AUTOTRACK")}


@module("tractometry", "bundles", "tract profiles along bundles", requires=("tractseg|autotrack", "fa", "mask"),
        optional=("micro", "peaks.csd", "peaks.gqi"), provides=("tractometry",), stage="post",
        params={"source": Param("all", "bundles from", ("all", "tractseg", "autotrack")),
                "nodes": Param(100, "points along each bundle", kind="int"),
                "streamlines": Param(2000, "streamlines tracked inside each TractSeg bundle mask", kind="int"),
                "metrics": Param([], "maps to profile (empty: every map in TENSOR and MICRO)", kind="list"),
                "bundles": Param([], "bundle names (empty: all)", kind="list")})
def m_tractometry(ctx, source, nodes, streamlines, metrics, bundles):
    """AFQ-style tract profiles (Yeatman 2012) with BUAN-style point assignment (Chandio 2020):
    every microstructure map sampled at N nodes along each TractSeg or AutoTrack bundle."""
    from ..tractometry import find_maps, run_tractometry
    maps = find_maps([ctx.out / "TENSOR", ctx.out / "MICRO"], list(metrics) or None)
    rec = {}
    peaks = {k[6:]: ctx.art[k] for k in ("peaks.csd", "peaks.gqi") if ctx.has(k)}
    for kind in ("tractseg", "autotrack"):
        if source not in ("all", kind) or not ctx.has(kind):
            continue
        for d in sorted(p for p in Path(ctx.art[kind]).iterdir() if p.is_dir() and p.name in peaks):
            ctx.log(f"── tract profiles: {kind} ({d.name}), {len(maps)} maps")
            o = ctx.out / "TRACTOMETRY" / f"{kind}_{d.name}"
            kw = ({"tractseg_dir": d, "peaks_path": peaks[d.name], "mask_path": ctx.art["mask"]} if kind == "tractseg"
                  else {"autotrack_dir": d})
            r = run_tractometry(o, maps, n_nodes=nodes, n_streamlines=streamlines, bundles=list(bundles) or None,
                                log=ctx.log, **kw)
            rec[f"{kind}_{d.name}"] = {"dir": str(o), "profiles": str(o / "profiles.tsv"), "metrics": r["metrics"],
                                       "bundles": len([b for b in r["bundles"].values() if "status" not in b])}
    ctx.steps["tractometry"] = rec
    return {"tractometry": str(ctx.out / "TRACTOMETRY")}


# ----------------------------------------------------------------------------- connectome
@module("connectome.act", "connectome", "structural connectome (ACT + SIFT2)",
        requires=("wmfod", "csf", "peaks.csd", "mask", "fa"), optional=("gm", "t1", "qa", "md", "n_shells"),
        provides=("connectome",), stage="post",
        params={"atlases": Param(["schaefer-100-7", "schaefer-400-7"], "cortical parcellations", ATLASES, kind="list"),
                "subcortex": Param("tian-s1", "subcortical atlas ('' for none; whole-brain atlases bring their own)", SUBCORTICAL + ("",)),
                "cerebellum": Param("suit", "cerebellar atlas ('' for none)", CEREBELLAR + ("",)),
                "streamlines": Param(100000, "number of streamlines", kind="int"),
                "use_t1": Param(True, "use the T1 for tissues and parcellation when given (recommended)"),
                "cortex": Param("volume", "template atlases placed by the MNI warp (volume), corrected by the subject's "
                                "own anatomical regions from the T1 (t1: BrainChop, no FreeSurfer), or with the "
                                "cortical surfaces (surface/auto: --freesurfer-dir, otherwise TopoFit)",
                                ("volume", "t1", "surface", "auto")),
                "angle": Param(22.5, "maximum turning angle per step (°)", kind="float"),
                "step": Param(0.5, "step size (mm)", kind="float"),
                "cutoff": Param(0.06, "FOD amplitude cutoff", kind="float")})
def m_connectome(ctx, atlases, subcortex, cerebellum, streamlines, use_t1, cortex, angle, step, cutoff):
    """Probabilistic ACT tracking, SIFT2 weights, parcellation in subject space, graph measures (micapipe-like)."""
    import nibabel as nib
    from .. import parcellation as pc
    from ..connectome_workflow import run_connectome
    names = tuple(atlases)
    use_t1 = use_t1 and ctx.has("t1")
    if ctx.art.get("n_shells") == 1 and not use_t1:
        raise ValueError("connectome on single-shell data needs a T1: two-tissue CSD has no grey-matter compartment")
    extra = tuple(x for x in (subcortex, cerebellum) if x)
    pc.install(names + extra, ctx.settings.get("connectome_atlas_dir"), log=ctx.log)
    t1r = None
    if use_t1:
        from ..t1seg import run_t1
        dimg = nib.load(ctx.art["preprocessed"])
        bv = np.loadtxt(str(ctx.art["preprocessed"]).replace(".nii.gz", ".bval"))
        ref = np.asarray(dimg.dataobj, np.float32)[..., bv < 50].mean(-1)
        ctx.log("── T1 segmentation and parcellation")
        t1r = run_t1(ctx.art["t1"], ctx.out / "CONNECTOME" / "T1", dwi_ref=ref, dwi_ref_affine=dimg.affine,
                     atlases=names, subcortex=subcortex or None, cerebellum=cerebellum or None,
                     atlas_directory=ctx.settings.get("connectome_atlas_dir"), cortex_source=cortex,
                     freesurfer_dir=ctx.settings.get("freesurfer_dir"), log=ctx.log)
    run_connectome(ctx.art["wmfod"], ctx.art.get("gm"), ctx.art["csf"], ctx.art["peaks.csd"], ctx.art["mask"],
                   ctx.art.get("qa") or ctx.art["fa"], ctx.out / "CONNECTOME", atlases=names,
                   subcortex=subcortex or None, cerebellum=cerebellum or None, n_tracts=streamlines,
                   maps={"FA": ctx.art["fa"], **({"MD": ctx.art["md"]} if ctx.has("md") else {})},
                   atlas_directory=ctx.settings.get("connectome_atlas_dir"), t1_result=t1r,
                   prob={"angle_deg": angle, "step_mm": step, "cutoff": cutoff}, log=ctx.log)
    ctx.steps["connectome"] = {"dir": str(ctx.out / "CONNECTOME"), "atlases": list(names),
                               "summary": str(ctx.out / "CONNECTOME" / "connectome.json")}
    return {"connectome": str(ctx.out / "CONNECTOME")}


# ----------------------------------------------------------------------------- Markov
@module("markov", "bundles", "Markov tractography: exact bundle densities, profiles, connectome",
        requires=("wmfod", "mask", "fa"),
        optional=("tractseg", "autotrack", "tractometry", "connectome", "md", "micro", "peaks.csd"),
        provides=("markov",), stage="post",
        params={"source": Param("all", "bundles from", ("all", "tractseg", "autotrack", "none")),
                "bundles": Param([], "bundle names (empty: all)", kind="list"),
                "connectome": Param([], "connectome atlases to compute without streamlines (needs the connectome "
                                    "step; e.g. schaefer-100-7)", ATLASES, kind="list"),
                "angle": Param(35.0, "maximum turn per one-voxel hop (degrees)", kind="float")})
def m_markov(ctx, source, bundles, connectome, angle):
    """After MPAT (rokemlab; independent implementation): probabilistic tracking written as an
    absorbing Markov chain and solved exactly, for TractSeg / AutoTrack bundles and parcellations."""
    from ..markov_workflow import discover, run_markov
    kw = discover(ctx.out, connectome=list(connectome) if ctx.has("connectome") else [])
    if connectome and not ctx.has("connectome"):
        ctx.log("  [NOTE] Markov connectome skipped: add the connectome step (it makes the parcellations)")
    if source in ("autotrack", "none"):
        kw.pop("tractseg_dir", None)
    if source in ("tractseg", "none"):
        kw.pop("autotrack_dir", None)
    r = run_markov(ctx.out / "MARKOV", angle_deg=angle, bundles=list(bundles) or None, log=ctx.log, **kw)
    ctx.steps["markov"] = {"dir": str(ctx.out / "MARKOV"), "summary": str(ctx.out / "MARKOV" / "markov.json"),
                           "sources": list(r.get("sources", {})),
                           "connectome": [k for k in (r.get("connectome") or {}) if k != "chain"]}
    return {"markov": str(ctx.out / "MARKOV")}


# ----------------------------------------------------------------------------- cerebellum
@module("cerebellum", "connectome", "cerebellum: parcellations, cerebellar tracts, cerebello-cerebral connectomes",
        requires=("preprocessed", "t1", "mask", "fa"), optional=("wmfod", "csf", "gm", "peaks.csd", "connectome", "md"),
        provides=("cerebellum",), stage="post",
        params={"atlases": Param(["lobules", "mdtb10", "buckner7", "nettekoven32"], "cerebellar parcellations",
                                 ("lobules", "mdtb10", "buckner7", "buckner17", "nettekoven32", "nettekoven68"),
                                 kind="list"),
                "tracts": Param(100000, "streamlines for cerebellar tracking (0: parcellation only; needs CSD)",
                                kind="int"),
                "cerebral_atlas": Param("", "cerebral parcellation for the connectomes ('' : a Schaefer 7-network one "
                                            "from the connectome step, else dk-t1)")})
def m_cerebellum(ctx, atlases, tracts, cerebral_atlas):
    """SUIT-style cerebellum-only registration; lobules and deep nuclei (Diedrichsen), functional
    atlases (MDTB, Buckner, Nettekoven); cerebellar tracts classified with the multi-subject
    cerebellar tract atlas (Carrasco Guerrero et al. 2026); connectomes per pathway."""
    import nibabel as nib
    from ..cerebellum import run_cerebellum
    t1dir = ctx.out / "CONNECTOME" / "T1"
    from ..t1seg import aligned_with_old_method, atlases_in, run_t1
    if not (t1dir / "T1w_template_warp.npz").exists() or aligned_with_old_method(t1dir):
        dimg = nib.load(ctx.art["preprocessed"])
        bv = np.loadtxt(str(ctx.art["preprocessed"]).replace(".nii.gz", ".bval"))
        ref = np.asarray(dimg.dataobj, np.float32)[..., bv < 50].mean(-1)
        ctx.log("── T1 segmentation (for the cerebellum)")
        run_t1(ctx.art["t1"], t1dir, dwi_ref=ref, dwi_ref_affine=dimg.affine, atlases=atlases_in(t1dir), log=ctx.log)
    kw = {}
    if tracts and ctx.has("wmfod"):
        maps = {"FA": ctx.art["fa"]}
        if ctx.has("md"):
            maps["MD"] = ctx.art["md"]
        kw = dict(fod_path=ctx.art["wmfod"], gm_path=ctx.art.get("gm"), csf_path=ctx.art["csf"],
                  mask_path=ctx.art["mask"], n_tracts=int(tracts), maps=maps, peaks_path=ctx.art.get("peaks.csd"))
    r = run_cerebellum(ctx.out / "CEREBELLUM", t1dir, atlases=tuple(atlases), cerebral_atlas=cerebral_atlas or None,
                       log=ctx.log, **kw)
    ctx.steps["cerebellum"] = {"dir": str(ctx.out / "CEREBELLUM"), "summary": str(ctx.out / "CEREBELLUM" / "cerebellum.json"),
                               "atlases": list(r.get("atlases", {})), "bundles": len(r.get("bundles", {}))}
    return {"cerebellum": str(ctx.out / "CEREBELLUM")}


# ----------------------------------------------------------------------------- fibre clusters
@module("bundles.clusters", "bundles", "fibre clusters: 42 named tracts with superficial white matter (TractCloud)",
        requires=("tractogram|connectome", "fa"), optional=("md", "micro"), provides=("clusters",), stage="post",
        params={"min_length": Param(40.0, "leave out shorter streamlines (mm; 40 as in the atlas)", kind="float")})
def m_clusters(ctx, min_length):
    """Every streamline of the whole-brain tractogram sorted into the tracts of the ORG atlas (Xue 2023),
    left and right, with the average of each map. Uses the connectome's tractogram when there is one."""
    from ..fibre_clusters import cluster_scan
    tck = None if ctx.has("connectome") else ctx.art["tractogram"]
    ctx.steps["clusters"] = cluster_scan(ctx.out, ctx.art["fa"], tck, log=ctx.log, min_length=min_length)
    return {"clusters": str(ctx.out / "FIBRE_CLUSTERS")}


# ----------------------------------------------------------------------------- regions without a T1
@module("regions.synthseg", "model", "brain regions from the b0 image, no T1 needed (SynthSeg)",
        requires=("preprocessed", "mask"), optional=("fa", "md"), provides=("regions",), stage="post", params={})
def m_regions(ctx):
    """32 brain regions labelled on the mean b0 with SynthSeg (Billot 2023), and the average of each
    TENSOR/MICRO map in them. For scans without a T1; needs `dmri-models install synthseg`."""
    from ..synthseg import run_regions, scan_inputs
    r = run_regions(*scan_inputs(ctx.out, ctx.art["preprocessed"], ctx.art["mask"]), ctx.out / "REGIONS", log=ctx.log)
    ctx.steps["regions"] = {"dir": str(ctx.out / "REGIONS"), "summary": str(ctx.out / "REGIONS" / "regions.json"),
                            "warnings": r["warnings"]}
    return {"regions": str(ctx.out / "REGIONS")}


# ----------------------------------------------------------------------------- report
@module("qa.report", "report", "QA report", requires=("preprocessed", "mask"), provides=("qa_report",), cache=False,
        stage="post", params={"pdf": Param(False, "also write QA_report.pdf (QA_report.html is always written)")})
def m_qa(ctx, pdf=False):
    """Interactive QA_report.html with every check, figure, finding, the acquisition advice and a viewer
    (and QA_report.pdf on request)."""
    from ..qa import build_report
    from ..accel import describe
    summary = {"input": str(ctx.art.get("source_dwi")), "steps": ctx.steps, "preprocessed": ctx.art["preprocessed"],
               "timings_s": dict(ctx.objects.get("timings", {})), "compute_device": describe(),
               **({"peak_memory_gb": dict(ctx.objects["memory"].peaks_gb), "peak_memory_gb_max": ctx.objects["memory"].peak_gb}
                  if ctx.objects.get("memory") else {}),
               "total_minutes": round((time.time() - ctx.objects.get("t_start", time.time())) / 60, 1)}
    if "advice" not in ctx.steps:
        try:
            from ..advisor import advise_files
            src = Path(str(ctx.art.get("source_dwi")))
            ctx.steps["advice"] = advise_files(src, bval=ctx.steps.get("import", {}).get("report", "").replace("_import.json", ".bval") or None,
                                               bvec=ctx.steps.get("import", {}).get("report", "").replace("_import.json", ".bvec") or None,
                                               sidecar=ctx.art.get("sidecar"), reverse=ctx.art.get("reverse"),
                                               fieldmap=ctx.art.get("fieldmap"), t1=ctx.art.get("t1"))
        except Exception:
            pass
    rep = build_report(ctx.out, summary, ctx.objects.get("import"), ctx.objects["fit"],
                       formats=("html", "pdf") if pdf else ("html",))
    ctx.objects["qa_report"] = str(rep)
    return {"qa_report": str(rep)}

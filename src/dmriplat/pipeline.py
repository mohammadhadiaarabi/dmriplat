"""dmri-preproc: the whole preprocessing chain in one command (PreQual-style), plus QA PDF.

Order (each step's reason is in its own module):
  import & checks → MP-PCA denoising → Gibbs removal → susceptibility field (reverse
  phase-encoded scan, or experimental T1 route) → eddy currents + motion + outliers, with
  the field, in one resampling → optional bias-field correction → tensor fit → QA report.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np


def _stem(path: Path) -> str:
    for ext in (".nii.gz", ".nii"):
        if path.name.endswith(ext):
            return path.name[: -len(ext)]
    return path.stem


def run_pipeline(dwi, out_dir, *, reverse=None, t1=None, fieldmap=None, fieldmap_magnitude=None,
                 bval=None, bvec=None, sidecar=None,
                 pe_dir=None, readout_time=None, reverse_pe=None, reverse_readout_time=None, denoise=True, degibbs="auto", slice_intensity="auto", bias=False,
                 ec_model="linear", eddy_iterations=5, models_directory=None, t1_sdc="synb0", fix_gradients=False,
                 recon=(), track=0, tractseg=False, tractseg_models=None, autotrack=False,
                 autotrack_tracts=None, autotrack_models=None, autotrack_workers=None, connectome=False,
                 connectome_atlases=("schaefer-100-7", "schaefer-400-7"), connectome_streamlines=100000,
                 connectome_atlas_dir=None, report_formats=("html",), micro=(), dki_repair=True, tractometry=False, markov=False, markov_connectome=(), cerebellum=False, regions=False, clusters=False, cerebellum_atlases=None, cerebellum_tracts=100000, cortex_source="volume", freesurfer_dir=None,
                 log=print) -> dict:
    if clusters and not recon:
        raise ValueError("--clusters needs fibre orientations: add --recon csd")
    if clusters and not (track or connectome):
        track = 50000                                  # fibre clusters need a whole-brain tractogram
    from .cli_preproc import biascorrect_main, degibbs_main, denoise_main
    from .eddy_workflow import run_eddy
    from .importer import import_dwi
    from .sdc import run_sdc
    from .tensor_workflow import run_tensor

    t_start = time.time()
    dwi, out = Path(dwi), Path(out_dir)
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)
    stem0 = dwi.with_name(_stem(dwi))
    steps, timings = {}, {}
    from .logutil import stamped
    from .memory import PeakMemory, system_memory_gb
    mem = PeakMemory()
    log = stamped(log)
    progress_path = out / "pipeline_progress.json"

    def save_progress(current=None):
        """Written after every stage, so a stopped run keeps its timings (pipeline.json, which
        dmri-batch takes as "finished", is only written at the end)."""
        rec = {"input": str(dwi), "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t_start)),
               "updated": time.strftime("%Y-%m-%d %H:%M:%S"), "running": current, "timings_s": timings,
               "peak_memory_gb": mem.peaks_gb,
               "minutes_so_far": round((time.time() - t_start) / 60, 1)}
        tmp = progress_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        tmp.replace(progress_path)

    def timed(name, fn):
        t = time.time()
        log(f"── {name}")
        save_progress(name)
        with mem.step(name):
            r = fn()
        timings[name] = round(time.time() - t, 1)
        save_progress(None)
        return r

    # 1. import & checks
    imp = timed("import and checks", lambda: import_dwi(
        dwi, bval=bval, bvec=bvec, sidecar=sidecar, pe_dir=pe_dir, readout_time=readout_time,
        fix_gradients=fix_gradients))
    paths = imp.save(work / "import")
    steps["import"] = {"report": paths["report"], "ok": imp.ok}
    if not imp.ok:
        raise ValueError("the input failed its checks; see " + paths["report"])
    # what this acquisition supports (single-/multi-shell …), for the log and the report
    try:
        from .advisor import advise_files
        adv = advise_files(dwi, bval=paths["bval"], bvec=paths["bvec"], sidecar=sidecar, reverse=reverse,
                           fieldmap=fieldmap, t1=t1)
        steps["advice"] = adv
        (work / "advice.json").write_text(json.dumps(adv, indent=2) + "\n", encoding="utf-8")
        log(f"  acquisition: {adv['summary']}")
        for it in adv["items"]:
            if it["level"] in ("caution", "not possible"):
                log(f"  [{it['level']}] {it['topic']}: {it['text']}")
        asked = {"micro_noddi": "noddi" in micro, "micro_dki": "dki" in micro}
        for k, on in asked.items():
            if on and not adv["recommended"].get(k):
                log(f"  [NOTE] {k[6:].upper()} was requested but this acquisition does not support it: it will be skipped")
    except Exception as exc:  # advice must never stop a run
        log(f"  (acquisition advice unavailable: {exc})")
    current = dwi
    cur_bval, cur_bvec = paths["bval"], paths["bvec"]  # canonical (and corrected, if fixed)
    _b = np.loadtxt(cur_bval).ravel()
    n_shells = len(np.unique(np.round(_b[_b > 50], -2)))
    if n_shells == 1:
        log("[INFO] single-shell data: two-tissue CSD (WM + CSF); DKI and NODDI are not possible")
        if connectome and t1 is None:
            raise ValueError("--connectome on single-shell data needs --t1: two-tissue CSD has no grey-matter "
                             "compartment for anatomically-constrained tracking")
    side = Path(sidecar) if sidecar else (Path(str(stem0) + ".json") if Path(str(stem0) + ".json").exists() else None)

    def stage(name: str) -> Path:
        p = work / f"{name}.nii.gz"
        for ext, src in ((".bval", cur_bval), (".bvec", cur_bvec), (".json", side)):
            if src:
                shutil.copyfile(src, str(work / name) + ext)
        return p

    # 2. denoising
    if denoise:
        target = stage("dwi_den")
        timed("MP-PCA denoising", lambda: denoise_main(
            [str(current), str(target), "--noise", str(work / "noise.nii.gz"),
             "--residual", str(work / "denoise_residual.nii.gz")]))
        steps["denoise"] = {"output": str(target), "noise": str(work / "noise.nii.gz"),
                            "residual": str(work / "denoise_residual.nii.gz"), "input": str(current)}
        current = target
    # 3. Gibbs ringing
    meta = json.loads(side.read_text(encoding="utf-8")) if side else {}
    from .sidecar import partial_fourier
    pf = partial_fourier(meta.get("PartialFourier"))
    do_gibbs = degibbs is True or (degibbs == "auto" and not (pf is not None and pf < 1))
    if do_gibbs:
        target = stage("dwi_dg")
        timed("Gibbs ringing removal", lambda: degibbs_main([str(current), str(target)]
                                                           + (["--json", str(side)] if side else [])))
        steps["degibbs"] = {"output": str(target), "input": str(current)}
        current = target
    elif degibbs == "auto":
        steps["degibbs"] = {"skipped": f"partial Fourier ({pf}) reported in the sidecar"}
    # 3b. odd/even slice intensity (interleaved acquisitions), before motion correction moves slices
    if slice_intensity != "off":
        from .preproc import slices as _sl
        target = stage("dwi_sl")
        rep_sl = timed("odd/even slice intensity", lambda: _sl.run(current, target, bval_path=cur_bval,
                                                                 sidecar=side, mode=slice_intensity, log=log))
        steps["slice_intensity"] = {k: v for k, v in rep_sl.items() if k != "per_volume_percent"}
        if rep_sl["applied"]:
            current = target
    # 4. susceptibility field: reverse phase-encoded scan > B0 field map > T1 (Synb0)
    field = None
    if reverse is None and fieldmap is not None:
        from .fieldmap import run_fieldmap
        fpath = Path(fieldmap)
        files = [fpath]
        kind = None
        if "phase1" in fpath.name:
            files.append(fpath.with_name(fpath.name.replace("phase1", "phase2")))
            kind = "phase"
        elif "phasediff" in fpath.name:
            kind = "phasediff"
        mag = fieldmap_magnitude
        if mag is None:
            for pat in ("magnitude1", "magnitude"):
                c = fpath.with_name(re.sub(r"(phasediff|phase1|fieldmap)", pat, fpath.name))
                if c.exists():
                    mag = c
                    break
        r = timed("susceptibility distortion (B0 field map)", lambda: run_fieldmap(
            current, {"files": files, "magnitude": mag, "kind": kind}, work / "sdc", bval=cur_bval, sidecar=side,
            pe_dir=pe_dir, readout_time=readout_time, t1=t1, log=log))
        rep = r.pop("report_data")
        steps["sdc"] = {**r, "route": "fieldmap"}
        if rep.get("warning"):
            log(f"[WARNING] {rep['warning']}")
        field = r["field_hz"]
    use_synb0 = reverse is None and fieldmap is None and t1 is not None
    if use_synb0 and t1_sdc == "register":
        pass  # experimental T1-registration route: needs no models
    elif use_synb0:
        from .synb0.models import installed as synb0_installed
        if not synb0_installed(Path(models_directory) if models_directory else None):
            use_synb0 = False
            log("[WARNING] no reverse phase-encoded scan and the Synb0 models are not installed "
                "(dmri-models install synb0): susceptibility distortion is NOT corrected; the T1 is still "
                "used for the connectome, aligned to the distorted diffusion data by a rigid transform")
            steps["sdc"] = {"skipped": "no reverse phase-encoded scan; Synb0 models not installed",
                            "warning": True}
    if reverse is not None or use_synb0:  # (field-map route handled above)
        res = timed("susceptibility distortion (field estimation)", lambda: run_sdc(
            current, reverse, work / "sdc", t1=t1 if reverse is None else None, models_directory=models_directory,
            main_bval=cur_bval, main_bvec=cur_bvec, main_json=side, main_pe=pe_dir,
            main_readout=readout_time, reverse_pe=reverse_pe, reverse_readout=reverse_readout_time,
            t1_method=t1_sdc, log=log))
        steps["sdc"] = {"report": res.outputs["report"], **res.outputs}
        field = res.outputs.get("field_hz")
        if field is None:
            log("note: readout time unknown, field not in Hz; eddy will run without it")
    elif "sdc" not in steps:
        steps["sdc"] = {"skipped": "no reverse phase-encoded scan, field map or T1 given"}
    # 5. eddy currents + motion (+ field)
    res = timed("eddy currents, motion, outliers", lambda: run_eddy(
        current, work / "eddy", bval=cur_bval, bvec=cur_bvec, sidecar=side, pe_dir=pe_dir,
        readout_time=readout_time, field_hz=field, order=ec_model, iterations=eddy_iterations, log=log))
    steps["eddy"] = res["outputs"]
    current = Path(res["outputs"]["dwi"])
    cur_bval, cur_bvec = res["outputs"]["bval"], res["outputs"]["bvec"]
    # 6. bias field
    if bias:
        target = stage("dwi_bias")
        timed("bias-field correction", lambda: biascorrect_main(
            [str(current), str(target), "--bval", str(cur_bval), "--field", str(work / "biasfield.nii.gz")]))
        steps["bias"] = {"output": str(target), "field": str(work / "biasfield.nii.gz")}
        current = target
    # 7. final outputs and tensor
    final = out / "PREPROCESSED"
    final.mkdir(exist_ok=True)
    stem = _stem(dwi)
    shutil.copyfile(current, final / f"{stem}_preproc.nii.gz")
    shutil.copyfile(cur_bval, final / f"{stem}_preproc.bval")
    shutil.copyfile(cur_bvec, final / f"{stem}_preproc.bvec")
    prov = current.with_name(_stem(current) + "_provenance.json")
    if prov.exists():
        shutil.copyfile(prov, final / f"{stem}_preproc_provenance.json")
    tens = timed("tensor fit", lambda: run_tensor(final / f"{stem}_preproc.nii.gz", out / "TENSOR"))
    steps["tensor"] = tens["outputs"]
    # 8. fibre orientations, tractography, bundles (optional)
    final_dwi = final / f"{stem}_preproc.nii.gz"
    brain = tens["fit"].mask
    if micro:
        from .micro_workflow import run_micro
        r = timed("microstructure (" + ", ".join(micro) + ")",
                  lambda: run_micro(final_dwi, out / "MICRO", mask=brain, models=tuple(micro), dki_repair=dki_repair, log=log))
        steps["micro"] = {"dir": str(out / "MICRO"), **r["outputs"]}
    peaks_files = {}
    if "csd" in recon:
        from .fod_workflow import run_fod
        r = timed("MSMT-CSD", lambda: run_fod(final_dwi, out / "FOD", mask=brain, log=log))
        steps["fod"] = r["outputs"]
        peaks_files["csd"] = r["outputs"]["peaks"]
    if "gqi" in recon:
        from .gqi_workflow import run_gqi
        r = timed("GQI", lambda: run_gqi(final_dwi, out / "GQI", mask=brain))
        steps["gqi"] = r["outputs"]
        peaks_files["gqi"] = r["outputs"]["peaks"]
    if track and peaks_files:
        from .image import load_nifti
        from .tracking import TrackingParams, save_streamlines, track as run_track
        (out / "TRACTOGRAPHY").mkdir(exist_ok=True)
        steps["tracking"] = {}
        for name, pf in peaks_files.items():
            def _do(pf=pf, name=name):
                im = load_nifti(pf)
                pk = im.get_data()
                vec = pk.reshape(pk.shape[:3] + (-1, 3))
                met = np.linalg.norm(np.nan_to_num(vec), axis=-1)
                res = run_track(vec, met, brain, im.affine, TrackingParams(n_tracts=track))
                p = out / "TRACTOGRAPHY" / f"{stem}_{name}.tck"
                save_streamlines(res.streamlines, p)
                (out / "TRACTOGRAPHY" / f"{stem}_{name}.json").write_text(json.dumps(res.stats, indent=2) + "\n", encoding="utf-8")
                return {"tck": str(p), "stats": res.stats}
            steps["tracking"][name] = timed(f"tractography ({name})", _do)
    if tractseg and peaks_files:
        from .tractseg.pipeline import run_tractseg
        steps["tractseg"] = {}
        for name, pf in peaks_files.items():
            # CSD: unthresholded peaks from the FOD, as TractSeg's training data were made
            src, is_fod = (steps["fod"]["wmfod"], True) if name == "csd" else (pf, False)
            r = timed(f"TractSeg ({name})", lambda src=src, is_fod=is_fod, name=name: run_tractseg(
                src, tens["outputs"]["FA"], out / "TRACTSEG" / name, models_directory=tractseg_models,
                fod=is_fod, log=log))
            steps["tractseg"][name] = {"segmentation": str(out / "TRACTSEG" / name / "bundle_segmentations.nii.gz"),
                                       "report": str(out / "TRACTSEG" / name / "tractseg.json"),
                                       "empty_bundles": r.report["empty_bundles"]}
            del r
            import gc
            gc.collect()
    if autotrack and peaks_files:
        from .autotrack import AutoTrackParams, run_autotrack
        from .autotrack_models import model_paths as at_paths
        mp = at_paths(autotrack_models)
        reg_img = steps["gqi"]["qa"] if "gqi" in steps else tens["outputs"]["FA"]
        maps = {"FA": tens["outputs"]["FA"], "MD": tens["outputs"]["MD"]}
        if "gqi" in steps:
            maps["QA"] = steps["gqi"]["qa"]
        steps["autotrack"] = {}
        for name, pf in peaks_files.items():
            r = timed(f"AutoTrack ({name})", lambda pf=pf, name=name: run_autotrack(
                pf, reg_img, out / "AUTOTRACK" / name, atlas_path=mp["atlas"], template_path=mp["template"],
                tracts=autotrack_tracts, mask_path=tens["outputs"]["mask"], params=AutoTrackParams(), maps=maps,
                log=log, workers=autotrack_workers))
            steps["autotrack"][name] = {"dir": str(out / "AUTOTRACK" / name),
                                        "stats": str(out / "AUTOTRACK" / name / "autotrack_stats.tsv"),
                                        "registration": r["summary"]["registration"]}
    if tractometry and ("tractseg" in steps or "autotrack" in steps):
        from .tractometry import find_maps, run_tractometry
        tmaps = find_maps([out / "TENSOR", out / "MICRO"])
        steps["tractometry"] = {}
        for kind in ("tractseg", "autotrack"):
            for name in steps.get(kind, {}):
                d = out / kind.upper() / name
                kw = ({"tractseg_dir": d, "peaks_path": peaks_files[name], "mask_path": tens["outputs"]["mask"]}
                      if kind == "tractseg" else {"autotrack_dir": d})
                o = out / "TRACTOMETRY" / f"{kind}_{name}"
                r = timed(f"tract profiles ({kind}, {name})",
                          lambda o=o, kw=kw: run_tractometry(o, tmaps, log=log, **kw))
                steps["tractometry"][f"{kind}_{name}"] = {
                    "dir": str(o), "profiles": str(o / "profiles.tsv"), "metrics": r["metrics"],
                    "bundles": len([b for b in r["bundles"].values() if "status" not in b])}
    if connectome:
        if "fod" not in steps:
            raise ValueError("--connectome needs --recon csd (FODs)")
        from . import parcellation as pc
        from .connectome_workflow import run_connectome
        names = tuple(connectome_atlases)
        pc.install(names + ("tian-s1", "suit"), connectome_atlas_dir, log=log)
        fo = steps["fod"]
        t1r = None
        if t1 is not None:
            import numpy as _np
            import nibabel as _nib
            from .t1seg import run_t1
            dimg = _nib.load(str(final_dwi))
            bv = _np.loadtxt(str(final / f"{stem}_preproc.bval"))
            ref = _np.asarray(dimg.dataobj, _np.float32)[..., bv < 50].mean(-1)
            t1r = timed("T1 segmentation and parcellation", lambda: run_t1(
                t1, out / "CONNECTOME" / "T1", dwi_ref=ref, dwi_ref_affine=dimg.affine, atlases=names,
                atlas_directory=connectome_atlas_dir, cortex_source=cortex_source, freesurfer_dir=freesurfer_dir,
                log=log))
        cs = timed("connectome", lambda: run_connectome(
            fo["wmfod"], fo.get("gm"), fo["csf"], fo["peaks"], tens["outputs"]["mask"],
            steps["gqi"]["qa"] if "gqi" in steps else tens["outputs"]["FA"], out / "CONNECTOME",
            atlases=names, n_tracts=connectome_streamlines,
            maps={"FA": tens["outputs"]["FA"], "MD": tens["outputs"]["MD"]}, atlas_directory=connectome_atlas_dir,
            t1_result=t1r, log=log))
        steps["connectome"] = {"dir": str(out / "CONNECTOME"), "atlases": list(names),
                               "summary": str(out / "CONNECTOME" / "connectome.json")}
    if markov:
        if "fod" not in steps:
            raise ValueError("--markov needs --recon csd (FODs)")
        from .markov_workflow import discover, run_markov
        mkw = discover(out, connectome=[a_ for a_ in markov_connectome if "connectome" in steps])
        r = timed("Markov tractography", lambda: run_markov(out / "MARKOV", log=log, **mkw))
        steps["markov"] = {"dir": str(out / "MARKOV"), "summary": str(out / "MARKOV" / "markov.json"),
                           "sources": list(r.get("sources", {})),
                           "connectome": [k for k in (r.get("connectome") or {}) if k != "chain"]}
    if clusters:
        from .fibre_clusters import cluster_scan
        trk = steps.get("tracking", {})
        tck = None if connectome else (trk.get("csd") or trk.get("gqi"))["tck"]
        steps["clusters"] = timed("fibre clusters (TractCloud)", lambda: cluster_scan(out, tens["outputs"]["FA"], tck, log=log))
    if regions:
        from .synthseg import run_regions, scan_inputs
        r = timed("brain regions (SynthSeg)", lambda: run_regions(
            *scan_inputs(out, final_dwi, tens["outputs"]["mask"]), out / "REGIONS", log=log))
        steps["regions"] = {"dir": str(out / "REGIONS"), "summary": str(out / "REGIONS" / "regions.json"),
                            "warnings": r["warnings"]}
    if cerebellum:
        if t1 is None:
            raise ValueError("--cerebellum needs the T1 (--t1): the cerebellum is parcellated on it")
        from .cerebellum import DEFAULT_ATLASES, run_cerebellum
        t1dir = out / "CONNECTOME" / "T1"
        from .t1seg import aligned_with_old_method, atlases_in, run_t1
        if not (t1dir / "T1w_template_warp.npz").exists() or not (t1dir / "T1w_5tt.nii.gz").exists() \
                or aligned_with_old_method(t1dir):
            import numpy as _np
            import nibabel as _nib
            dimg = _nib.load(str(final_dwi))
            bv = _np.loadtxt(str(final / f"{stem}_preproc.bval"))
            ref = _np.asarray(dimg.dataobj, _np.float32)[..., bv < 50].mean(-1)
            timed("T1 segmentation (for the cerebellum)", lambda: run_t1(
                t1, t1dir, dwi_ref=ref, dwi_ref_affine=dimg.affine, atlases=atlases_in(t1dir), log=log))
        ckw = {}
        if "fod" in steps and cerebellum_tracts:
            fo = steps["fod"]
            ckw = dict(fod_path=fo["wmfod"], gm_path=fo.get("gm"), csf_path=fo["csf"], peaks_path=fo["peaks"],
                       mask_path=tens["outputs"]["mask"], n_tracts=cerebellum_tracts,
                       maps={"FA": tens["outputs"]["FA"], "MD": tens["outputs"]["MD"],
                             "RD": tens["outputs"].get("RD"), "AD": tens["outputs"].get("AD")})
            ckw["maps"] = {k: v for k, v in ckw["maps"].items() if v}
        r = timed("cerebellum", lambda: run_cerebellum(out / "CEREBELLUM", t1dir,
                                                       atlases=tuple(cerebellum_atlases or DEFAULT_ATLASES),
                                                       log=log, **ckw))
        steps["cerebellum"] = {"dir": str(out / "CEREBELLUM"), "summary": str(out / "CEREBELLUM" / "cerebellum.json"),
                               "atlases": list(r.get("atlases", {})), "bundles": len(r.get("bundles", {}))}
    from .accel import describe
    mem.stop()
    summary = {"input": str(dwi), "steps": steps, "timings_s": timings,
               "peak_memory_gb": mem.peaks_gb, "peak_memory_gb_max": mem.peak_gb,
               "system_memory_gb": system_memory_gb(), "compute_device": describe(),
               "total_minutes": round((time.time() - t_start) / 60, 1),
               "preprocessed": str(final / f"{stem}_preproc.nii.gz")}
    (out / "pipeline.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    # 8. QA report
    from .qa import build_report
    pdf = timed("QA report", lambda: build_report(out, summary, imp, tens["fit"], formats=report_formats))
    summary["qa_report"] = str(pdf)
    try:  # a Methods section with numbered references, from this run's records
        from .methods import write_methods
        summary["methods"] = str(write_methods(out, summary))
        log(f"methods text: {summary['methods']}")
    except Exception as exc:
        log(f"[WARNING] could not write METHODS.md: {exc}")
    (out / "pipeline.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="dmri-preproc",
        description="Full diffusion preprocessing with a PDF QA report: import checks, MP-PCA "
                    "denoising, Gibbs removal, susceptibility correction (reverse phase-encoded "
                    "scan, or experimental T1 route), eddy-current and motion correction with "
                    "outlier replacement and b-vector rotation, optional bias correction, tensor fit.")
    p.add_argument("dwi", help="raw 4D diffusion series (.nii/.nii.gz) with .bval/.bvec (and .json)")
    p.add_argument("-o", "--out", required=True, help="output folder")
    p.add_argument("--reverse", help="reverse phase-encoded b0 scan for distortion correction")
    p.add_argument("--fieldmap", help="B0 field map for distortion correction when there is no --reverse scan: a BIDS "
                                      "*_phasediff, *_phase1 (phase2 found beside it) or *_fieldmap image")
    p.add_argument("--fieldmap-magnitude", help="its magnitude image (default: *_magnitude1 / *_magnitude beside it)")
    p.add_argument("--t1", help="T1-weighted image: used for the connectome (5TT + parcellation, recommended) and, "
                                "only when no --reverse scan is given, for the experimental Synb0-DisCo distortion route")
    p.add_argument("--t1-sdc", choices=("synb0", "register"), default="synb0",
                   help="distortion correction from the T1 when there is no reverse scan or field map: "
                        "'synb0' (default; Synb0-DisCo, needs its models) or 'register' (experimental: b0 "
                        "registered to the T1 along the phase-encoding axis; see the manual's validation "
                        "before relying on it)")
    p.add_argument("--models-dir", help="Synb0 models folder (for --t1)")
    p.add_argument("--bval")
    p.add_argument("--bvec")
    p.add_argument("--json", dest="sidecar")
    p.add_argument("--pe-dir", help="phase-encoding direction if no sidecar, e.g. j-")
    p.add_argument("--readout-time", type=float, help="total readout time (s) if no sidecar")
    p.add_argument("--reverse-pe", help="phase-encoding direction of the --reverse scan, overriding its sidecar "
                                        "(e.g. j when the sidecar is wrong, as in OpenNeuro ds001226)")
    p.add_argument("--reverse-readout-time", type=float, help="total readout time (s) of the --reverse scan")
    p.add_argument("--no-denoise", action="store_true")
    p.add_argument("--degibbs", choices=["auto", "on", "off"], default="auto",
                   help="auto (default): on unless the sidecar reports partial Fourier")
    p.add_argument("--bias", action="store_true", help="bias-field correction (off by default, as in PreQual)")
    p.add_argument("--ec-model", choices=["linear", "quadratic"], default="linear")
    p.add_argument("--eddy-iterations", type=int, default=5)
    p.add_argument("--micro", default="", help="microstructure maps: any of dti,dki,fwdti,noddi (or 'all'); "
                                               "models the acquisition cannot support are skipped with a reason")
    p.add_argument("--no-dki-repair", action="store_true",
                   help="with --micro dki: do not repair voxels with impossible (negative) kurtosis (clip them to 0)")
    p.add_argument("--recon", default="", help="fibre orientation models after preprocessing: csd, gqi or csd,gqi")
    p.add_argument("--track", type=int, default=0, metavar="N",
                   help="deterministic tractography with N streamlines on each --recon model's peaks")
    p.add_argument("--tractseg", action="store_true",
                   help="TractSeg 72-bundle segmentation on each --recon model's peaks (dmri-models install tractseg)")
    p.add_argument("--tractseg-models", help="TractSeg models folder")
    p.add_argument("--cortex-source", choices=("volume", "t1", "surface", "auto"), default="volume",
                   help="placing template atlases (Schaefer…) in the subject: MNI warp (volume); the warp corrected by the "
                        "subject's own anatomical regions from the T1 (t1: BrainChop, no FreeSurfer); the subject's "
                        "cortical surfaces (surface: --freesurfer-dir, otherwise TopoFit); auto: surfaces when "
                        "available, otherwise t1 when BrainChop is installed")
    p.add_argument("--freesurfer-dir", help="FreeSurfer/FastSurfer subject folder (surf/lh.white, lh.pial, lh.sphere.reg)")
    p.add_argument("--slice-intensity", choices=("auto", "on", "off"), default="auto",
                   help="odd/even slice intensity correction for interleaved acquisitions (auto: when detected, >1%%)")
    p.add_argument("--pdf-report", action="store_true",
                   help="also write QA_report.pdf (the interactive QA_report.html is always written)")
    p.add_argument("--regions", action="store_true",
                   help="average measures in 32 brain regions found on the b0 image, no T1 needed (SynthSeg; "
                        "dmri-models install synthseg)")
    p.add_argument("--clusters", action="store_true",
                   help="fibre clusters: sort the whole-brain streamlines into 42 named tracts, with superficial white "
                        "matter (TractCloud; dmri-models install tractcloud; adds --track 50000 without a connectome)")
    p.add_argument("--cerebellum", action="store_true",
                   help="cerebellum module (needs --t1): SUIT-style cerebellar registration, structural (lobules, "
                        "nuclei) and functional (MDTB, Buckner, Nettekoven) parcellations, cerebellar tracts "
                        "(multi-subject atlas, with --recon csd) and cerebello-cerebral connectomes")
    p.add_argument("--cerebellum-atlases", default="",
                   help="comma list (default lobules,mdtb10,buckner7,nettekoven32; also buckner17, nettekoven68)")
    p.add_argument("--cerebellum-tracts", type=int, default=100000,
                   help="streamlines for cerebellar tracking (0: parcellation only)")
    p.add_argument("--markov", action="store_true",
                   help="Markov tractography (after MPAT): exact bundle densities and density-weighted profiles "
                        "for the TractSeg / AutoTrack bundles (needs --recon csd)")
    p.add_argument("--markov-connectome", default="",
                   help="comma list of connectome atlases to also compute with the Markov chain (needs --connectome), "
                        "e.g. schaefer-100-7")
    p.add_argument("--tractometry", action="store_true",
                   help="tract profiles: every TENSOR/MICRO map along each TractSeg/AutoTrack bundle (100 nodes)")
    p.add_argument("--autotrack", action="store_true",
                   help="atlas-guided bundle tracking (after DSI Studio AutoTrack) on each --recon model "
                        "(dmri-models install autotrack --from human.tt.gz)")
    p.add_argument("--autotrack-tracts", help="comma list of bundle names (default: AutoTrack's default set)")
    p.add_argument("--autotrack-models", help="AutoTrack models folder")
    p.add_argument("--autotrack-workers", type=int,
                   help="bundles tracked at the same time (default: from cores and free memory, ~0.8 GB each)")
    p.add_argument("--connectome", action="store_true",
                   help="micapipe-style structural connectome (probabilistic ACT, SIFT2-style weights, "
                        "Schaefer/Tian/SUIT); needs --recon csd")
    p.add_argument("--connectome-atlases", default="schaefer-100-7,schaefer-400-7")
    p.add_argument("--connectome-streamlines", type=int, default=100000)
    p.add_argument("--fix-gradients", action="store_true",
                   help="apply the gradient-orientation fix if the import check finds a flip/swap")
    p.add_argument("--threads", type=int, default=None,
                   help="CPU cores to use (default: all; or set DMRIPLAT_THREADS)")
    p.add_argument("--device", choices=["auto", "cpu", "mps", "cuda", "torch-cpu"], default=None,
                   help="compute device: auto (default: Apple GPU or NVIDIA GPU if present, else CPU), "
                        "cpu, mps (Apple GPU), cuda (NVIDIA), torch-cpu; or set DMRIPLAT_DEVICE")
    return p


def main(argv=None) -> int:
    p = build_parser()
    a = p.parse_args(argv)
    from . import accel
    accel.set_device(a.device)
    accel.set_threads(a.threads)
    try:
        s = run_pipeline(a.dwi, a.out, reverse=a.reverse, t1=a.t1, fieldmap=a.fieldmap,
                         fieldmap_magnitude=a.fieldmap_magnitude, bval=a.bval, bvec=a.bvec,
                         sidecar=a.sidecar, pe_dir=a.pe_dir, readout_time=a.readout_time,
                         reverse_pe=a.reverse_pe, reverse_readout_time=a.reverse_readout_time,
                         denoise=not a.no_denoise,
                         degibbs={"auto": "auto", "on": True, "off": False}[a.degibbs],
                         bias=a.bias, ec_model=a.ec_model, eddy_iterations=a.eddy_iterations,
                         models_directory=Path(a.models_dir) if a.models_dir else None, t1_sdc=a.t1_sdc,
                         fix_gradients=a.fix_gradients,
                         micro=(("dti", "dki", "fwdti", "noddi") if a.micro.strip() == "all"
                                else tuple(x.strip() for x in a.micro.split(",") if x.strip())),
                         dki_repair=not a.no_dki_repair,
                         recon=tuple(x for x in a.recon.split(",") if x), track=a.track, tractseg=a.tractseg, tractometry=a.tractometry, cerebellum=a.cerebellum, regions=a.regions, clusters=a.clusters, cerebellum_atlases=tuple(x for x in a.cerebellum_atlases.split(',') if x) or None, cerebellum_tracts=a.cerebellum_tracts, markov=a.markov, markov_connectome=tuple(x for x in a.markov_connectome.split(',') if x), slice_intensity=a.slice_intensity, cortex_source=a.cortex_source, freesurfer_dir=a.freesurfer_dir,
                         tractseg_models=Path(a.tractseg_models) if a.tractseg_models else None,
                         autotrack=a.autotrack, autotrack_tracts=a.autotrack_tracts, autotrack_workers=a.autotrack_workers,
                         autotrack_models=Path(a.autotrack_models) if a.autotrack_models else None,
                         connectome=a.connectome, connectome_atlases=tuple(a.connectome_atlases.split(",")),
                         report_formats=("html", "pdf") if a.pdf_report else ("html",),
                         connectome_streamlines=a.connectome_streamlines,
                         log=lambda m: print(m, file=sys.stderr))
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"Done in {s['total_minutes']} min (peak memory {s.get('peak_memory_gb_max', '?')} GB). "
          f"Preprocessed: {s['preprocessed']}\nQA report: {s['qa_report']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

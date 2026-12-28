"""Ready-made workflows. Each is an ordinary workflow: write one out with
``dmri-workflow new <preset> -o my.toml``, edit it, run it."""

from __future__ import annotations

PREPROC = [{"module": "denoise.mppca"}, {"module": "gibbs.subvoxel"}, {"module": "intensity.slices"}, {"module": "distortion.auto"},
           {"module": "eddy"}]

PRESETS = {
    "standard": {
        "description": "dmri-preproc's default: denoising, Gibbs, distortion (best available), eddy, tensor, QA",
        "steps": PREPROC + [{"module": "tensor"}, {"module": "qa.report"}]},
    "full": {
        "description": "everything for multi-shell data with a T1: all microstructure models, CSD and GQI, "
                       "tractography, TractSeg, connectome",
        "steps": PREPROC + [{"module": "tensor"}, {"module": "micro", "models": ["dti", "dki", "fwdti", "noddi"]},
                            {"module": "fod.msmt_csd"}, {"module": "odf.gqi"},
                            {"module": "track.deterministic", "streamlines": 100000},
                            {"module": "bundles.tractseg"}, {"module": "tractometry"}, {"module": "connectome.act"}, {"module": "qa.report"}]},
    "single-shell": {
        "description": "one b-value: DTI and free water, two-tissue CSD, TractSeg; the connectome needs a T1",
        "steps": PREPROC + [{"module": "tensor"}, {"module": "micro", "models": ["dti", "fwdti"]},
                            {"module": "fod.msmt_csd"}, {"module": "bundles.tractseg"}, {"module": "tractometry"}, {"module": "qa.report"}]},
    "connectome": {
        "description": "preprocessing, CSD and the structural connectome (T1 recommended)",
        "steps": PREPROC + [{"module": "tensor"}, {"module": "fod.msmt_csd"}, {"module": "connectome.act"},
                            {"module": "qa.report"}]},
    "already-preprocessed": {
        "description": "data preprocessed elsewhere (denoised, distortion- and motion-corrected): models, "
                       "tractography and bundles only",
        "steps": [{"module": "tensor"}, {"module": "micro", "models": ["dti", "dki", "fwdti", "noddi"]},
                  {"module": "fod.msmt_csd"}, {"module": "track.deterministic"}, {"module": "bundles.tractseg"}, {"module": "tractometry"},
                  {"module": "qa.report"}]},
    "quick-qa": {
        "description": "a fast first look: motion and outliers (2 iterations), tensor, QA report",
        "steps": [{"module": "eddy", "iterations": 2}, {"module": "tensor"}, {"module": "qa.report"}]},
}


def preset(name: str) -> dict:
    if name not in PRESETS:
        raise ValueError(f"unknown preset {name!r}; presets: {', '.join(PRESETS)}")
    p = PRESETS[name]
    steps = [{"module": s["module"], "params": {k: v for k, v in s.items() if k != "module"}} for s in p["steps"]]
    return {"name": name, "description": p["description"], "steps": steps}


def analysis_from_options(opt: dict) -> dict:
    """The analysis steps of the GUI's guided options as a workflow without preprocessing, for a scan
    that is already preprocessed ("skip preprocessing"): run on that scan's PREPROCESSED series."""
    if opt.get("clusters") and not (opt.get("track") or opt.get("connectome")):
        opt = {**opt, "track": 50000}
    s = [{"module": "tensor"}]
    models = [m for m in ("dti", "dki", "fwdti", "noddi") if opt.get("micro_" + m)]
    if models:
        s.append({"module": "micro", "models": models, "dki_repair": opt.get("dki_repair") is not False})
    if opt.get("csd") or opt.get("connectome") or opt.get("markov") or opt.get("cerebellum"):
        s.append({"module": "fod.msmt_csd"})
    if opt.get("gqi"):
        s.append({"module": "odf.gqi"})
    if not (opt.get("csd") or opt.get("gqi")) and (opt.get("track") or opt.get("tractseg") or opt.get("autotrack")):
        s.append({"module": "fod.msmt_csd"})
    if opt.get("track"):
        s.append({"module": "track.deterministic", "streamlines": int(opt["track"])})
    if opt.get("tractseg") or opt.get("tractometry") and not opt.get("autotrack"):
        s.append({"module": "bundles.tractseg"})
    if opt.get("autotrack"):
        s.append({"module": "bundles.autotrack", **({"tracts": opt["autotrack_tracts"]} if opt.get("autotrack_tracts") else {})})
    if opt.get("tractometry"):
        s.append({"module": "tractometry"})
    if opt.get("markov"):
        s.append({"module": "markov"})
    if opt.get("connectome"):
        c = {"module": "connectome.act"}
        if opt.get("connectome_atlases"):
            c["atlases"] = [a.strip() for a in str(opt["connectome_atlases"]).split(",") if a.strip()]
        if opt.get("connectome_streamlines"):
            c["streamlines"] = int(opt["connectome_streamlines"])
        s.append(c)
    if opt.get("cerebellum"):
        s.append({"module": "cerebellum"})
    if opt.get("clusters"):
        s.append({"module": "bundles.clusters"})
    if opt.get("regions"):
        s.append({"module": "regions.synthseg"})
    s.append({"module": "qa.report"})
    return {"name": "analysis-only", "description": "analysis of an existing preprocessing (no preprocessing steps)",
            "steps": [{"module": x["module"], "params": {k: v for k, v in x.items() if k != "module"}} for x in s]}

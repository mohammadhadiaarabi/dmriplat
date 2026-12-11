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

"""Guided pipeline builder for people new to diffusion MRI.

The user answers questions in plain words ("what do you want to learn?", "how much time?"),
and :func:`plan` turns those answers, plus what the subject's data can support (from
:mod:`dmriplat.advisor`) and what is installed, into a pipeline: the run options, and for every
step whether it will run, why (in beginner language), what it produces, where to look at it
afterwards, and a rough time.

    plan(goals=["tissue", "tracts"], depth="standard", advice=advise_files(...),
         subject={"t1": ..., "reverse": ...}, installed=models_status())
"""

from __future__ import annotations

# --------------------------------------------------------------------------- questions
GOALS = {
    "quality": dict(
        title="Check that my scan is usable",
        text="See head motion, artefacts and distortion, and get a quality report. Always included.",
        example="Is this scan good enough to analyse?"),
    "tissue": dict(
        title="Measure white-matter tissue (FA, MD, …)",
        text="Maps of how water moves in each voxel, which change with damage, ageing or development.",
        example="Is FA lower in patients than in controls?"),
    "tracts": dict(
        title="Study named white-matter tracts",
        text="Find tracts such as the arcuate fasciculus or the corticospinal tract, and measure "
             "FA, MD and other values along each one.",
        example="Is the left arcuate fasciculus different after a stroke?"),
    "streamlines": dict(
        title="See the fibre pathways in 3D",
        text="Whole-brain tractography: lines that follow the main fibre directions, to explore and teach.",
        example="What does white-matter architecture look like?"),
    "network": dict(
        title="Map connections between brain regions (connectome)",
        text="How strongly each pair of brain regions is connected, and network measures such as efficiency.",
        example="Is the brain network less efficient in this disease?"),
    "regions": dict(
        title="Compare brain regions (no T1 needed)",
        text="The average FA, MD and other values in 32 regions such as the thalamus or hippocampus, found on "
             "the diffusion scan itself.",
        example="Is diffusion in the thalamus different in patients?"),
    "clusters": dict(
        title="Sort all fibres, with superficial white matter",
        text="Every fibre pathway gets a name: 42 tracts, including the short fibres just under the cortex that join "
             "neighbouring gyri.",
        example="Are the short frontal fibres different in autism?"),
    "cerebellum": dict(
        title="Study the cerebellum",
        text="Cerebellar lobules and nuclei, the cerebellar tracts, and cerebellum–cerebrum connections.",
        example="How is the cerebellum connected to the frontal lobe?"),
}
DEPTHS = {
    "quick": dict(title="Quick look", text="Fewest steps and fewer streamlines. Good for a first try or a class demo."),
    "standard": dict(title="Standard", text="The usual analysis for a study. Recommended."),
    "thorough": dict(title="Thorough", text="Everything the data supports, more streamlines. Takes longest."),
}

# --------------------------------------------------------------------------- steps
# stage, title, plain explanation, what it gives, where to look, rough minutes on a laptop
STEPS = {
    "denoise": ("Clean the images", "Noise removal (MP-PCA)",
                "Removes the random noise every MRI image has, so every later step is more reliable.",
                "cleaner images", "QA report → Preprocessing", 2),
    "degibbs_auto": ("Clean the images", "Ringing removal (Gibbs)",
                     "Removes ripples at sharp edges, for example next to the ventricles.",
                     "cleaner edges", "QA report → Preprocessing", 1),
    "sdc": ("Clean the images", "Distortion correction",
            "Diffusion images are stretched near the sinuses and ears. A second scan with the opposite "
            "direction, a field map or the T1 is used to undo it.",
            "images that line up with the anatomy", "QA report → Distortion", 3),
    "eddy": ("Clean the images", "Motion and eddy-current correction",
             "Aligns every image to the others and undoes the head movement and the distortions made by the "
             "scanner's gradients.", "motion plot, corrected images", "QA report → Motion", 4),
    "bias": ("Clean the images", "Brightness correction (N4)",
             "Removes the smooth brightness changes caused by the head coil.", "even brightness", "Viewer", 1),
    "micro_dti": ("Fit models", "Tensor (DTI)",
                  "The basic model: one ellipsoid per voxel. Gives FA (how directional water movement is) and MD "
                  "(how much it moves).", "FA, MD, AD, RD, colour FA maps", "Viewer → Tensor (DTI)", 1),
    "micro_fwdti": ("Fit models", "Free water",
                    "Separates fluid (CSF) from tissue, so tissue values are not biased by nearby fluid.",
                    "free-water fraction, corrected FA", "Viewer → Microstructure models", 2),
    "micro_dki": ("Fit models", "Kurtosis (DKI)",
                  "Measures how complex the tissue is; sensitive in grey matter where FA is low. Needs two or "
                  "more b-values.", "kurtosis maps (MK, AK, RK)", "Viewer → Microstructure models", 2),
    "micro_noddi": ("Fit models", "Neurite density and dispersion (NODDI)",
                    "Estimates how densely packed and how spread out the axons and dendrites are. Needs two or "
                    "more b-values.", "NDI, ODI, free-water maps", "Viewer → Microstructure models", 4),
    "csd": ("Fit models", "Fibre directions (CSD)",
            "Finds all fibre directions in each voxel, including where bundles cross. Needed for tracts, "
            "TractSeg and connectomes.", "fibre-direction maps, tissue maps", "Viewer → CSD tissues", 3),
    "gqi": ("Fit models", "Fibre directions (GQI)",
            "A second, model-free way to find fibre directions; gives the QA map.", "QA, GFA maps",
            "Viewer → GQI", 1),
    "track_on": ("Find pathways", "Whole-brain tractography",
                 "Draws lines (streamlines) that follow the fibre directions through the whole brain.",
                 "streamlines in 3D", "Viewer → Streamlines", 2),
    "tractseg": ("Find pathways", "Named tracts (TractSeg)",
                 "A trained network outlines 72 named tracts, such as the arcuate fasciculus.",
                 "72 tract masks", "Bundles tab", 4),
    "tractometry": ("Measure", "Tract profiles",
                    "Measures FA, MD and the other maps at 100 points along each tract, ready to compare between "
                    "people.", "profile plots and tables", "QA report → Tract profiles", 2),
    "clusters": ("Measure", "Fibre clusters (TractCloud)",
                 "A trained network gives every streamline the name of its tract, left and right, and the maps are averaged "
                 "in each tract. Eight of the 42 tracts are superficial white matter.",
                 "tracts in 3D, a table of tracts and values", "Bundles tab", 3),
    "regions": ("Measure", "Brain regions without a T1 (SynthSeg)",
                "A trained network finds 32 brain regions on the b = 0 image, and the maps are averaged in each one.",
                "a table of regions and values", "QA report → Brain regions", 2),
    "connectome": ("Measure", "Structural connectome",
                   "Tracks between brain regions using the anatomy from the T1, then counts the connections "
                   "between every pair of regions.", "connectivity matrices, network measures",
                   "Connectome tab", 30),
    "t1_guided": ("Measure", "Regions from your own anatomy",
                  "Divides the subject's own T1 into regions, so connections use this person's anatomy, not a "
                  "template's.", "individual atlases", "Connectome tab", 5),
    "cerebellum": ("Measure", "Cerebellum module",
                   "Cerebellar lobules and nuclei, the cerebellar tracts and cerebellum–cerebrum connections.",
                   "cerebellar maps, tracts and connectomes", "Bundles tab and Connectome tab", 40),
    "qa": ("Report", "Quality report and Methods",
           "One interactive page with every check, figure and map, and a Methods text with references.",
           "QA_report.html, METHODS.md", "QA report → Methods & references", 1),
}
STAGES = ["Your data", "Clean the images", "Fit models", "Find pathways", "Measure", "Report"]


def _step(key, on, why_on="", why_off="", needed_by=None):
    stage, title, text, gives, where, minutes = STEPS[key]
    return {"key": key, "stage": stage, "title": title, "text": text, "gives": gives, "where": where,
            "minutes": minutes if on else 0, "on": bool(on), "reason": why_on if on else why_off,
            "needed_by": needed_by or []}


def plan(goals, depth="standard", *, advice=None, subject=None, installed=None, preprocessed=False, reuse=False) -> dict:
    """Turn plain answers into run options plus an explained step list.

    goals: keys of GOALS; depth: quick | standard | thorough; advice: advisor.advise() output;
    subject: the workspace subject (dwi, t1, reverse, fieldmap); installed: models_status()."""
    goals = set(goals or []) | {"quality"}
    if depth not in DEPTHS:
        depth = "standard"
    adv = advice or {}
    subject = subject or {}
    installed = installed or {}
    scheme = adv.get("scheme", "single-shell")
    multi = scheme == "multi-shell"
    angular = scheme in ("multi-shell", "single-shell", "cartesian")   # enough directions for CSD/GQI
    t1 = bool(subject.get("t1"))
    rev, fmap = bool(subject.get("reverse")), bool(subject.get("fieldmap"))
    synb0 = bool(installed.get("synb0"))
    quick, thorough = depth == "quick", depth == "thorough"

    want_bundles = "tracts" in goals or "cerebellum" in goals
    want_conn = "network" in goals or "cerebellum" in goals
    S, warn = [], []

    # data
    data = []
    data.append(f"{adv.get('label', 'diffusion data').capitalize()}"
                + (f": {', '.join('b=' + format(s['b'], 'g') for s in adv.get('shells', []))}" if adv.get("shells") else ""))
    data.append("T1 anatomical image: yes" if t1 else "T1 anatomical image: no")
    data.append("Distortion scan: " + ("reverse phase-encoding" if rev else "field map" if fmap else "none"))

    # preprocessing
    if preprocessed:
        for k in ("denoise", "degibbs_auto", "sdc", "eddy", "bias"):
            S.append(_step(k, False, why_off=("Already preprocessed in this workspace: the analysis reuses that "
                                              "preprocessing." if reuse else "Your data was already preprocessed "
                                              "elsewhere: doing it twice would damage the images.")))
    else:
        S.append(_step("denoise", True, "Always worth it on raw data."))
        S.append(_step("degibbs_auto", True, "On by default; switched off automatically when the scan used "
                                             "partial Fourier."))
        if rev or fmap:
            S.append(_step("sdc", True, "You have " + ("a reverse phase-encoded scan." if rev else "a field map.")))
        elif t1 and synb0:
            S.append(_step("sdc", True, "No distortion scan, so an undistorted image is synthesised from the T1 "
                                        "(Synb0-DisCo)."))
        else:
            S.append(_step("sdc", False, why_off="No reverse phase-encoded scan, field map"
                                                 + (" or Synb0 model (install it in the Models tab)." if t1 else
                                                    " or T1: distortion stays in the images.")))
            warn.append("Distortion will not be corrected: tracts near the frontal and temporal lobes may be bent. "
                        "If you can, acquire a short reverse phase-encoded b = 0 scan next time.")
        S.append(_step("eddy", True, "Always needed: heads move during a scan."))
        S.append(_step("bias", True, "Cheap and helps the brain mask."))

    # models
    tissue = bool({"tissue", "tracts", "regions", "clusters"} & goals)
    tc_ok = bool(installed.get("tractcloud"))
    want_clu = "clusters" in goals and tc_ok
    S.append(_step("micro_dti", True, "The standard maps everyone reports; also used to check the other steps."))
    if tissue:
        S.append(_step("micro_fwdti", not quick,
                       "Removes fluid contamination" + ("." if multi else " (with one b-value this is an estimate: "
                                                                          "compare it only within one protocol)."),
                       "Skipped in a quick look."))
        S.append(_step("micro_dki", multi and not quick, "Your data has several b-values.",
                       "Skipped in a quick look." if multi else "Not possible: needs two or more b-values; your "
                                                                "data has one."))
        S.append(_step("micro_noddi", multi and not quick, "Your data has several b-values.",
                       "Skipped in a quick look." if multi else "Not possible: needs two or more b-values; your "
                                                                "data has one."))
    else:
        for k in ("micro_fwdti", "micro_dki", "micro_noddi"):
            S.append(_step(k, False, why_off="Not needed for your questions (tick 'Measure white-matter tissue' to add it)."))
    need_fod = want_bundles or want_conn or want_clu or "streamlines" in goals
    needers = [g for g, on in (("tracts", want_bundles), ("connectome", want_conn), ("fibre clusters", want_clu), ("3D pathways", "streamlines" in goals)) if on]
    if need_fod and not angular:
        warn.append("Your data has too few gradient directions for fibre directions, so tracts and connectomes "
                    "are not possible. DTI maps are still made.")
    S.append(_step("csd", need_fod and angular, "Needed for " + ", ".join(needers) + ".",
                   "Not possible: too few gradient directions." if need_fod else
                   "Not needed for your questions.", needed_by=needers))
    S.append(_step("gqi", ("streamlines" in goals or thorough) and angular,
                   "Gives the QA map used for whole-brain tractography.", "Not needed for your questions."))

    # pathways
    S.append(_step("track_on", ("streamlines" in goals or thorough or want_clu and not want_conn) and angular,
                   "So you can see the pathways in 3D." if "streamlines" in goals or not want_clu else "Fibre clusters need it.", "Not needed for your questions."))
    ts_ok = bool(installed.get("tractseg"))
    S.append(_step("tractseg", want_bundles and angular and ts_ok, "Finds the 72 named tracts.",
                   ("TractSeg is not installed: Models tab → TractSeg → Install." if want_bundles and not ts_ok else
                    "Not possible: too few gradient directions." if want_bundles else "Not needed for your questions.")))
    if want_bundles and not ts_ok:
        warn.append("Install TractSeg in the Models tab to get named tracts.")
    S.append(_step("tractometry", "tracts" in goals and angular and ts_ok and not quick,
                   "Turns each tract into numbers you can compare between people.",
                   "Skipped in a quick look." if quick and "tracts" in goals else "Needs TractSeg." if "tracts" in goals
                   else "Not needed for your questions."))

    S.append(_step("clusters", want_clu and angular, "You asked for all fibres, with superficial white matter.",
                   ("TractCloud is not installed: Models tab → tractcloud → Install." if not tc_ok else
                    "Not possible: too few gradient directions.") if "clusters" in goals else "Not needed for your questions."))
    if "clusters" in goals and not tc_ok:
        warn.append("Install TractCloud in the Models tab to sort the fibres into tracts.")

    ss_ok = bool(installed.get("synthseg"))
    S.append(_step("regions", "regions" in goals and ss_ok, "You asked for averages in brain regions.",
                   "SynthSeg is not installed: Models tab → synthseg → Install." if "regions" in goals else
                   "Not needed for your questions."))
    if "regions" in goals and not ss_ok:
        warn.append("Install SynthSeg in the Models tab to get averages in brain regions.")

    # connectome and cerebellum
    S.append(_step("connectome", want_conn and angular,
                   "Builds the network" + (" using the anatomy from your T1." if t1 else
                                           "; without a T1 the regions come from a template and the result is "
                                           "less accurate."),
                   "Not needed for your questions." if not want_conn else "Not possible: too few gradient directions."))
    if want_conn and not t1:
        warn.append("A T1 image makes connectomes much more accurate (tracking stops at the grey matter).")
    bc = bool(installed.get("brainchop"))
    S.append(_step("t1_guided", want_conn and t1 and bc and not quick, "Uses this person's own anatomy.",
                   "Needs a T1." if want_conn and not t1 else
                   "Install BrainChop in the Models tab to use it." if want_conn and not bc else
                   "Skipped in a quick look." if want_conn else "Not needed for your questions."))
    S.append(_step("cerebellum", "cerebellum" in goals and t1 and angular, "You asked about the cerebellum.",
                   "Needs a T1 image." if "cerebellum" in goals else "Not needed for your questions."))
    if "cerebellum" in goals and not t1:
        warn.append("The cerebellum module needs a T1 image: add one in Overview → Edit….")
    S.append(_step("qa", True, "Always made."))

    on = {s["key"]: s["on"] for s in S}
    options = {
        "denoise": on.get("denoise", False), "degibbs": "auto" if on.get("degibbs_auto") else "off",
        "bias": on.get("bias", False), "fix_gradients": True, "device": "auto",
        "csd": on["csd"], "gqi": on["gqi"], "track": (100000 if thorough else 30000 if quick else 50000) if on["track_on"] else 0,
        "tractseg": on["tractseg"], "autotrack": False, "tractometry": on["tractometry"], "markov": False,
        "markov_connectome": False, "autotrack_tracts": "", "connectome": on["connectome"], "surface_cortex": False,
        "t1_guided": on["t1_guided"], "cerebellum": on["cerebellum"], "regions": on["regions"],
        "clusters": on["clusters"],
        "micro_dti": True, "micro_dki": on["micro_dki"], "dki_repair": True, "micro_fwdti": on["micro_fwdti"], "micro_noddi": on["micro_noddi"],
        "connectome_atlases": "schaefer-100-7" if quick else "schaefer-100-7,schaefer-400-7" + (",dk-t1" if on["t1_guided"] else ""),
        "connectome_streamlines": 50000 if quick else 200000 if thorough else 100000,
        "ec_model": "quadratic" if thorough else "linear", "eddy_iterations": 3 if quick else 5,
    }
    if preprocessed:   # the simple pipeline always preprocesses: run the same steps as a module workflow instead
        models = [m for m, k in (("dti", "micro_dti"), ("dki", "micro_dki"), ("fwdti", "micro_fwdti"),
                                 ("noddi", "micro_noddi")) if on.get(k)]
        steps = [{"module": "tensor", "params": {}}, {"module": "micro", "params": {"models": models}}]
        for key, mod, par in (("csd", "fod.msmt_csd", {}), ("gqi", "odf.gqi", {}),
                              ("track_on", "track.deterministic", {"streamlines": options["track"]}),
                              ("tractseg", "bundles.tractseg", {}), ("tractometry", "tractometry", {}),
                              ("regions", "regions.synthseg", {}),
                              ("connectome", "connectome.act", {}), ("clusters", "bundles.clusters", {}), ("cerebellum", "cerebellum", {})):
            if on.get(key):
                steps.append({"module": mod, "params": par})
        steps.append({"module": "qa.report", "params": {}})
        options = {"workflow": {"name": "guided-preprocessed", "description": "built by the guided mode for "
                                "data preprocessed elsewhere", "steps": steps}, "device": "auto"}
    # the "simple options" checkboxes of the GUI, for "adjust these options"
    checks = {k: on.get(k, False) for k in ("denoise", "degibbs_auto", "bias", "micro_dti", "micro_dki", "micro_fwdti",
                                            "micro_noddi", "csd", "gqi", "track_on", "tractseg", "tractometry",
                                            "connectome", "t1_guided", "cerebellum", "regions", "clusters")}
    checks.update(dki_repair=True, fix_gradients=True, use_gpu=True, autotrack=False, markov=False, markov_connectome=False,
                  surface_cortex=False)
    minutes = sum(s["minutes"] for s in S)
    look: dict[str, list] = {}   # tab -> sections, in pipeline order: "Viewer: Tensor (DTI), Microstructure models"
    for s in S:
        if s["on"]:
            tab, _, sec = s["where"].partition(" → ")
            for t in tab.split(" and "):
                lst = look.setdefault(t, [])
                if sec and sec not in lst:
                    lst.append(sec)
    look = [f"{t}: {', '.join(v)}" if v else t for t, v in look.items()]
    return {"goals": sorted(goals), "depth": depth, "data": data, "steps": S, "stages": STAGES,
            "warnings": warn, "options": options, "checks": checks,
            "minutes": [int(minutes * 0.7), int(minutes * 1.5) + 1], "where_to_look": look}


def questions() -> dict:
    return {"goals": GOALS, "depths": DEPTHS}

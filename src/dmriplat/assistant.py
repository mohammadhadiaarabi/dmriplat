"""The dmriplat assistant: a chat in the GUI that answers questions about the study and runs
dmriplat's own functions.

It uses dmriplat's own small model: IBM Granite 4 350M (Apache 2.0) fine-tuned only on these
tools, run with ONNX Runtime on the user's computer (``dmri-models install assistant``, about
0.46 GB; see ``dmriplat.assistant_local``). No model server, no internet.

What the model can do is limited to the tools below. Reading tools run at once; the tools that
start work (``run_pipeline``, ``export_study``) only *propose*: the GUI shows the exact request
and the user approves it with a click. The model never sees files, a shell or the network.
Numbers in answers come from tool results; terms are explained from dmriplat's glossary.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

SYSTEM = ("You are the assistant inside dmriplat, a diffusion MRI analysis program used by students. "
          "Answer briefly and simply. Use the tools to look things up or to act; never invent numbers or scan names: "
          "values must come from tool results. If no tool can do what is asked, say so.")
MAX_ROUNDS = 4


def _t(name, desc, props, req=()):
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": list(req)}}}


S = {"type": "string"}
TOOLS = [
    _t("list_scans", "List the scans in the study, optionally only those with a given status.",
       {"status": {"type": "string", "enum": ["all", "processed", "needs_review", "failed", "not_processed"]}}),
    _t("get_scan_summary", "Quality checks and main results of one scan (motion, SNR, warnings, FA...).",
       {"scan": {**S, "description": "scan id, e.g. sub-003"}}, ["scan"]),
    _t("get_measure", "One value for one scan: a measure (FA, MD, NODDI_NDI...) in a bundle (e.g. AF_left, CST_right) or whole brain.",
       {"scan": S, "measure": S, "bundle": {**S, "description": "bundle name, or 'whole_brain'"}}, ["scan", "measure"]),
    _t("explain_term", "Explain a diffusion MRI term from dmriplat's glossary (e.g. FA, MD, NODDI, tractography, b-value).",
       {"term": S}, ["term"]),
    _t("open_viewer", "Show a map or bundle of one scan in the viewer.",
       {"scan": S, "item": {**S, "description": "map (FA, MD, ...) or bundle name"}}, ["scan", "item"]),
    _t("run_pipeline", "Start processing scans (needs the user's approval).",
       {"scans": {"type": "array", "items": S}, "recon": {"type": "string", "enum": ["dti", "csd", "gqi"]},
        "micro": {"type": "array", "items": {"type": "string", "enum": ["dki", "fwdti", "noddi"]}},
        "tractography": {"type": "boolean"}}, ["scans"]),
    _t("plot_tract_profile", "Plot a bundle's profile along the tract for the whole study, optionally grouped by a participant column.",
       {"bundle": S, "metric": S, "group_by": S, "view": {"type": "string", "enum": ["bundle", "lr", "asym"]}}, ["bundle", "metric"]),
    _t("export_study", "Export maps in MNI space and CSV tables for statistics software.",
       {"maps": {"type": "boolean"}, "tables": {"type": "boolean"}, "resolution_mm": {"type": "number", "enum": [1, 2]}}),
]
KNOWN = {t["function"]["name"] for t in TOOLS}
ACT = {"run_pipeline", "export_study"}          # need the user's approval
UI = {"open_viewer", "plot_tract_profile"}       # done by the GUI


# ----------------------------------------------------------------------------- status
MODEL_NAME = "dmriplat assistant (Granite 4 350M, fine-tuned)"


def status(ws=None) -> dict:
    """Whether the built-in model is installed, and where."""
    from .assistant_local import MODEL_VERSION, available, installed_version, model_dir
    ok = available()
    v = installed_version() if ok else 0
    return {"model": MODEL_NAME, "installed": ok, "model_dir": str(model_dir()), "version": v,
            "update": bool(ok and v < MODEL_VERSION), "install": "dmri-models install assistant"}


# ----------------------------------------------------------------------------- study context and tools
def _rows(ws):
    from .cohort import cohort
    return cohort(ws)


def study_names(ws, rows=None) -> tuple:
    """(bundles, maps) found in the study's processed scans."""
    from .export import scan_maps
    from .tract_cohort import _sources, read_profiles_ok, _profile_file
    rows = rows if rows is not None else _rows(ws)["rows"]
    bundles, maps = set(), set()
    for r in rows[:30]:
        if r.get("state") != "processed":
            continue
        out = Path(ws.out_dir(r["scan"]))
        maps.update(k for k in scan_maps(out) if k != "mask")
        for f in _sources(out).values():
            try:
                bundles.update(b for b, _ in read_profiles_ok(_profile_file(f)))
            except (OSError, ValueError):
                pass
        for j in out.glob("TRACTSEG/*/tractseg.json"):          # bundles segmented, even without profiles
            try:
                bundles.update((json.loads(j.read_text(encoding="utf-8")).get("bundle_volumes_ml") or {}).keys())
            except (OSError, ValueError):
                pass
        bundles.update(p.stem for p in out.glob("AUTOTRACK/*/*.tck"))
        if bundles and maps:
            break
    return bundles, maps


AT_SIDE = re.compile(r"(?<=[a-z])([LR])(?=$|_)")
AT_SYN = {"pyramidal": "corticospinal", "fascicle": "fasciculus", "fasciculi": "fasciculus", "cingulate": "cingulum",
          "callosal": "callosum", "arcuate": "arcuate", "aslant": "aslant"}


def at_parts(name: str):
    """An AutoTrack bundle name → (its words, side 'L'/'R' or None):
    'Association_ArcuateFasciculusL' → ({'arcuate', 'fasciculus'}, 'L')."""
    rest = name.split("_", 1)[1] if re.match(r"^(Association|Commissure|Projection\w*|Cerebellum)_", name) else name
    m = AT_SIDE.search(rest)
    side = m.group(1) if m else None
    if m:
        rest = rest[:m.start()] + rest[m.end():]
    words = {w.lower() for w in re.findall(r"[A-Z]?[a-z]+|\d+", rest)}
    return words, side


def is_autotrack(name: str) -> bool:
    return bool(re.match(r"^(Association|Commissure|Projection\w*|Cerebellum)_[A-Z]", name))


def _resolve_autotrack(name: str, bundles, text: str):
    """A bundle asked for in words or by its TractSeg abbreviation, among AutoTrack's bundles
    ("left arcuate" → Association_ArcuateFasciculusL)."""
    from .glossary import BUNDLES
    at = [x for x in bundles if is_autotrack(x)]
    if not at:
        return None
    q = re.sub(r"_(left|right|l|r)$", "", str(name), flags=re.I)
    words = {AT_SYN.get(w, w) for w in re.findall(r"[a-z]+|\d+", q.lower())}
    if q.upper() in {k.upper() for k in BUNDLES}:                      # "AF" → arcuate fascicle
        full = next(v for k, v in BUNDLES.items() if k.upper() == q.upper())
        words = {AT_SYN.get(w, w) for w in re.findall(r"[a-z]+", full.lower().split("—")[0].split("(")[0])}
    words -= {"the", "of", "and", "tract", "tracts", "bundle", "bundles", "fiber", "fibers", "fibre", "fibres", "left", "right",
              "autotrack", "auto", "track", "atlas", "dsi", "studio", "from", "in", "l", "r"}
    if not words:
        return None
    hits = [x for x in at if words <= {AT_SYN.get(w, w) for w in at_parts(x)[0]}]
    if not hits:
        return None
    said, nm = (text or "").lower(), str(name).lower()
    side = "L" if re.search(r"\bleft\b", nm + " " + said) or re.search(r"_(l|left)$", nm) else \
        "R" if re.search(r"\bright\b", nm + " " + said) or re.search(r"_(r|right)$", nm) else None
    if side:
        hits = [x for x in hits if at_parts(x)[1] in (side, None)] or hits
    if len(hits) == 1:
        return "ok", hits[0]
    bases = {(frozenset(at_parts(x)[0])) for x in hits}
    if len(bases) == 1 and len(hits) == 2:
        return "sides", sorted(hits, key=lambda x: at_parts(x)[1] != "L")
    return "unknown", sorted(hits)[:6]


def bundle_in_question(val: str, question: str, bundles) -> str:
    """The model's bundle checked against the question's words: an AutoTrack name keeps only the
    parts the question says (so dmriplat asks for a side or a part not said), and a name the model
    made up is replaced by the bundle the question names ("show left AF")."""
    from .glossary import BUNDLES
    qn = _norm(question)
    if val and _norm(val) in qn:
        return val
    qw = {AT_SYN.get(w, w) for w in re.findall(r"[a-z]+|\d+", question.lower())}
    side = " left" if re.search(r"\bleft\b", question, re.I) else " right" if re.search(r"\bright\b", question, re.I) else ""
    if is_autotrack(val):
        words, _ = at_parts(val)
        said = {AT_SYN.get(w, w) for w in words} & qw
        if said - {"fasciculus", "tract"}:
            at = re.search(r"auto\s*track", question, re.I) or all(is_autotrack(x) for x in bundles)
            return ("autotrack " if at else "") + " ".join(sorted(said)) + side   # TractSeg's, unless AutoTrack is asked
    elif val and {_norm(x) for x in bundles} & {_norm(val)}:
        base = re.sub(r"_(left|right|l|r)$", "", val, flags=re.I)
        return base if base != val and not side else val           # "show bundle of AF": ask which side
    for x in sorted(bundles, key=len, reverse=True):                 # a study bundle named as such
        if len(x) > 3 and _norm(x) in qn:
            return x
    for k in sorted(BUNDLES, key=len, reverse=True):                 # an abbreviation: "left AF"
        if re.search(r"(?<![A-Za-z])" + re.escape(k) + r"(?![a-z])", question):
            return k                                                  # the side is read from the question
    return val


def resolve_bundle(name: str, bundles, text: str = ""):
    """A bundle the user named → ("ok", name) | ("sides", [left, right]) | ("unknown", suggestions).
    "AF" names two bundles (AF_left, AF_right): the side is taken from the question if it says
    left or right, otherwise the user is asked."""
    from .glossary import BUNDLES
    b = {_norm(x): x for x in bundles}
    if _norm(name) not in b and (re.search(r"auto\s*track", f"{name} {text}", re.I) or not any(not is_autotrack(x) for x in bundles)):
        got = _resolve_autotrack(name, bundles, text)              # asked for AutoTrack's bundle
        if got:
            return got
    name = re.sub(r"\b(fibers?|fibres?|bundles?|tracts?|of|the|map)\b", " ", str(name), flags=re.I).strip() or str(name)
    n = _norm(name)
    if n in b:
        return "ok", b[n]
    generic = {"fascicle", "fasciculus", "fasciculi", "tract", "radiation", "radiations", "left", "right", "the", "of", "and"}
    words_in = set(re.findall(r"[a-z]+", name.lower()))
    best, base = 0, name
    for k, v in BUNDLES.items():                                   # "arcuate fasciculus" → AF
        kw = set(re.findall(r"[a-z]+", v.lower().split("—")[0].split("(")[0])) - generic
        present = _norm(k) in b or _norm(k) + "left" in b
        if kw and kw <= words_in and (len(kw), present) > (best, False) and (len(kw) > best or present):
            best, base = len(kw), k
    sides = [b[x] for x in (_norm(base) + "left", _norm(base) + "right", _norm(base) + "l", _norm(base) + "r") if x in b]
    words = re.findall(r"[a-z]+", (text or "").lower())
    if sides:
        for side in ("left", "right"):
            if side in words or side in str(name).lower():
                hit = [x for x in sides if x.lower().endswith(side) or x.endswith("_" + side[0].upper())]
                if hit:
                    return "ok", hit[0]
        return ("sides", sides[:2]) if len(sides) >= 2 else ("ok", sides[0])
    if _norm(base) in b:
        return "ok", b[_norm(base)]
    got = _resolve_autotrack(name, bundles, text)                  # only AutoTrack has it (aslant, fornix…)
    if got:
        return got
    sugg = [x for x in sorted(bundles) if n[:2] and _norm(x).startswith(n[:2])][:6]
    return "unknown", sugg


def examples(ws) -> str:
    """Example questions with this study's own names, for when the assistant cannot help."""
    rows = _rows(ws)["rows"]
    scan = next((r["scan"] for r in rows if r.get("state") == "processed"), rows[0]["scan"] if rows else "sub-01")
    bundles, _ = study_names(ws, rows)
    b = "AF_left" if "AF_left" in bundles else (sorted(bundles)[0] if bundles else "AF_left")
    return (f"Try for example: “What is the FA of {scan} in {b}?”, “Show the FA map of {scan}”, "
            f"“Plot FA along {b} by group” or “Which scans need review?”.")


def context(ws) -> str:
    """What the model is told about the study: scan names, participant columns, bundles, maps."""
    c = _rows(ws)
    rows = c["rows"]
    if not rows:
        return "\nStudy context: no scans yet."
    scans = [r["scan"] for r in rows]
    cols = c.get("metadata_columns") or []
    levels = {}
    for col in cols:
        v = sorted({str((r.get("metadata") or {}).get(col, "")).strip() for r in rows} - {""})
        if 0 < len(v) <= 6:
            levels[col] = v
    colstr = ", ".join(f"{k} ({', '.join(levels[k])})" if k in levels else k for k in cols) or "none"
    bundles, maps = study_names(ws, rows)
    return (f"\nStudy context: {len(scans)} scans, {scans[0]} to {scans[-1]}. Participant columns: {colstr}. "
            f"Bundles: {', '.join(sorted(bundles)) or 'none yet'}. Maps: {', '.join(sorted(maps)) or 'FA, MD, AD, RD'}. "
            "In run_pipeline, scans ['all'] means every scan. "
            "Act directly with a tool when the request is clear; ask only when it is really ambiguous.")


def _norm(s) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def _find_scan(rows, scan):
    want = _norm(scan)
    for r in rows:
        if _norm(r["scan"]) == want:
            return r
    hits = [r for r in rows if want and want in _norm(r["scan"])]
    return hits[0] if len(hits) == 1 else None


STATUS_OF = {"processed": lambda r: r.get("state") == "processed",
             "needs_review": lambda r: r.get("auto_status") == "review",
             "failed": lambda r: r.get("state") == "failed",
             "not_processed": lambda r: r.get("state") not in ("processed", "failed", "running", "queued"),
             "all": lambda r: True}


def run_tool(ws, name: str, args: dict) -> dict:
    """Run a reading tool and return its result (JSON-able)."""
    args = {k: (v[0] if isinstance(v, list) and len(v) == 1 and k in ("recon", "status", "measure", "bundle", "scan", "metric")
                else v) for k, v in (args or {}).items()}
    c = _rows(ws)
    rows = c["rows"]
    if name == "list_scans":
        st = args.get("status") or "all"
        f = STATUS_OF.get(st, STATUS_OF["all"])
        hit = [r["scan"] for r in rows if f(r)]
        return {"status": st, "count": len(hit), "scans": hit[:60] + (["…"] if len(hit) > 60 else [])}
    if name == "get_scan_summary":
        r = _find_scan(rows, args.get("scan", ""))
        if r is None:
            return {"error": f"no scan {args.get('scan')!r} in this study"}
        keep = ("scan", "state", "auto_status", "qa_flags", "cohort_flags", "mean_fd_mm", "max_translation_mm",
                "outlier_slices_pct", "snr_b0", "brain_volume_ml", "FA_median_brain", "protocol", "has_t1", "has_reverse",
                "last_error", "in_sample")
        out = {k: r.get(k) for k in keep if r.get(k) not in (None, [], "")}
        out["decision"] = (r.get("decision") or {}).get("decision")
        return out
    if name == "get_measure":
        r = _find_scan(rows, args.get("scan", ""))
        if r is None:
            return {"error": f"no scan {args.get('scan')!r} in this study"}
        return _measure(ws, rows, r, str(args.get("measure", "FA")), str(args.get("bundle") or "whole_brain"))
    if name == "explain_term":
        return _explain(str(args.get("term", "")))
    return {"error": f"unknown tool {name}"}


def _measure(ws, rows, r, measure, bundle):
    from .export import scan_measures
    m_norm, b_norm = _norm(measure), _norm(bundle)

    def pick(mm):
        if b_norm in ("wholebrain", "brain", ""):
            for k, (fam, lbl, v) in mm.items():
                if fam == "whole-brain" and _norm(k).startswith(m_norm):
                    return k, lbl, v
            for k, (fam, lbl, v) in mm.items():
                if fam == "microstructure" and _norm(k) == "wm" + m_norm:
                    return k, lbl, v
            return None
        for k, (fam, lbl, v) in mm.items():
            parts = k.split(":")
            if fam in ("bundles", "cerebellum") and _norm(parts[-2]) == b_norm and _norm(parts[-1]) == m_norm:
                return k, lbl, v
        return None
    got = pick(scan_measures(ws.out_dir(r["scan"]), r))
    if got is None:
        return {"error": f"{measure} in {bundle} is not available for {r['scan']} (not processed with that step?)"}
    key, lbl, val = got
    others = []
    for o in rows:
        if o.get("state") == "processed" and o["scan"] != r["scan"]:
            x = scan_measures(ws.out_dir(o["scan"]), o).get(key)
            if x is not None:
                others.append(x[2])
    out = {"scan": r["scan"], "measure": measure, "bundle": bundle, "label": lbl, "value": round(val, 6)}
    if len(others) >= 3:
        import statistics
        out.update(study_mean=round(statistics.fmean(others), 6), study_sd=round(statistics.stdev(others), 6),
                   n_other_scans=len(others))
    return out


def _explain(term: str) -> dict:
    from .glossary import ALIASES, BUNDLES, MAPS, STEPS
    t = term.strip()
    n = _norm(t)
    for k, e in MAPS.items():
        if _norm(k) == n or _norm(e.get("name", "")).startswith(n) or _norm(ALIASES.get(t, "")) == _norm(k):
            return {"term": k, **{x: e[x] for x in ("name", "units", "what", "typical", "reading") if x in e}}
    for k, v in BUNDLES.items():
        if _norm(k) == n or _norm(v) == n:
            return {"term": k, "what": v}
    for k, v in EXTRA_TERMS.items():
        if _norm(k) == n or n in [_norm(a) for a in v[0]]:
            return {"term": k, "what": v[1]}
    for k, v in STEPS.items():
        if _norm(k) == n or n in _norm(k):
            return {"term": t, "what": v}
    for k, e in MAPS.items():                     # looser: the term inside a map's name
        if n and n in _norm(e.get("name", "")):
            return {"term": k, **{x: e[x] for x in ("name", "what", "reading") if x in e}}
    return {"error": f"'{term}' is not in dmriplat's glossary",
            "hint": "say so, and do not make up a definition"}


EXTRA_TERMS = {
    "b-value": (["bvalue", "b value", "b"], "How strongly an image is sensitised to diffusion (s/mm²). b = 0 images have no "
                "diffusion weighting; higher b-values (1000, 2000, 3000) show slower, more restricted water motion and "
                "are needed for models such as DKI and NODDI."),
    "tractography": (["tractography", "tracking", "fibre tracking", "fiber tracking"],
                     "Reconstructing the paths of white-matter bundles by following the main diffusion directions from voxel "
                     "to voxel. The result is a set of streamlines: models of bundle trajectories, not individual axons."),
    "streamline": (["streamlines"], "One line produced by tractography, following the estimated fibre direction. Thousands "
                   "together outline a bundle; their number is not a count of axons."),
    "tract profile": (["profile", "tractometry"], "A measure (FA, MD…) read at 100 points along a bundle, so the same "
                      "position can be compared between people; differences are often local."),
    "MNI space": (["mni", "standard space", "template space"], "A standard brain coordinate system. Warping every brain "
                  "to it makes the same coordinates the same anatomical place in everyone, for voxel-wise group analysis."),
    "DTI": (["diffusion tensor imaging", "tensor"], "The diffusion tensor model: describes diffusion in each voxel by an "
            "ellipsoid, giving FA, MD, AD and RD. Simple and robust, but it cannot represent crossing fibres."),
    "CSD": (["constrained spherical deconvolution", "fod", "fiber orientation distribution"],
            "Constrained spherical deconvolution: estimates several fibre directions per voxel (a fibre orientation "
            "distribution), so tractography can follow bundles through crossings."),
    "SNR": (["signal to noise", "signal-to-noise ratio"], "Signal-to-noise ratio: how strong the signal is compared with "
            "the noise. Low SNR makes every measure noisier and biases some (FA is overestimated in noise)."),
    "head motion": (["motion", "framewise displacement", "fd"], "Movement of the head during the scan. It is corrected "
                    "by registration, but strong motion still blurs the data and can bias FA; mean framewise "
                    "displacement summarises it."),
    "connectome": (["connectivity matrix", "structural connectome"], "A table of how strongly every pair of brain "
                   "regions is connected by streamlines, from an atlas and whole-brain tractography."),
}

from .terms import TERMS as _TERMS  # noqa: E402
for _k, _v in _TERMS.items():                     # new terms; for known ones, their other names too
    EXTRA_TERMS[_k] = (EXTRA_TERMS[_k][0] + _v[0], EXTRA_TERMS[_k][1]) if _k in EXTRA_TERMS else _v


# ----------------------------------------------------------------------------- proposals (need approval)
MICRO_NAMES = {"dti": "DTI", "dki": "DKI", "fwdti": "free-water DTI", "noddi": "NODDI"}


STEP_WORDS = {   # analysis steps a request can name → (GUI option, words on the approval card)
    "connectome": (r"connectom|connectivity|\bnetwork", {"connectome": True}, "structural connectome (ACT, SIFT2, atlases)"),
    "autotrack": (r"auto\s*track", {"autotrack": True}, "AutoTrack bundles"),
    "bundles": (r"tract\s*seg|bundle segmentation|segment\w* (the )?bundles", {"tractseg": True}, "TractSeg bundles"),
    "profiles": (r"tractometry|tract profil|along.?tract|profiles", {"tractometry": True}, "tract profiles"),
    "markov": (r"markov", {"markov": True}, "Markov tractography"),
    "tracking": (r"tractography|tracking|streamlines", {"track": 50000}, "whole-brain tractography"),
    "dki": (r"\bdki\b|kurtosis", {"micro_dki": True}, "DKI"),
    "noddi": (r"noddi", {"micro_noddi": True}, "NODDI"),
    "fwdti": (r"free.?water|fwdti", {"micro_fwdti": True}, "free-water DTI"),
    "cerebellum": (r"cerebell", {"cerebellum": True}, "cerebellum"),
}


def steps_named(question: str) -> list:
    """The analysis steps a request names ("run connectome analysis" → ['connectome'])."""
    return [k for k, (rx, _, _) in STEP_WORDS.items() if re.search(rx, question, re.I)]


def analysis_only(args: dict) -> dict:
    """Options for analysing scans that are already preprocessed (the GUI's "skip preprocessing"):
    the requested steps, or by default microstructure, CSD, tracking, TractSeg and tract profiles."""
    if args.get("steps"):
        opts = {"skip_preproc": True, "device": "auto"}
        for k in args["steps"]:
            opts.update(STEP_WORDS[k][1])
        return {"options": opts, "parts": ["tensor"] + [STEP_WORDS[k][2] for k in args["steps"]]}
    micro = [m for m in (args.get("micro") or []) if m in MICRO_NAMES] or ["dti", "dki", "fwdti", "noddi"]
    rec = args.get("recon") if not isinstance(args.get("recon"), list) else (args["recon"] or [None])[0]
    opts = {"skip_preproc": True, "device": "auto", **{"micro_" + m: True for m in micro}}
    opts["gqi" if rec == "gqi" else "csd"] = True
    opts.update(track=50000, tractseg=True, tractometry=True)
    parts = ["tensor", "microstructure (" + ", ".join(MICRO_NAMES[m] for m in micro) + ")",
             "GQI" if rec == "gqi" else "CSD fibre orientations", "whole-brain tractography", "TractSeg bundles", "tract profiles"]
    return {"options": opts, "parts": parts}


def describe_action(name: str, args: dict) -> dict:
    """What an action would do, in plain words, plus the exact request dmriplat will send."""
    if name == "run_pipeline" and args.get("preprocessing") is False:
        scans = args.get("scans") or []
        a = analysis_only(args)
        return {"title": "Analyse (no preprocessing)",
                "text": f"Analyse {('every scan' if scans == ['all'] else ', '.join(scans))} from its existing preprocessed data, "
                        "without preprocessing again: " + "; ".join(a["parts"]) + ".",
                "request": {"scans": scans, "options": a["options"]}}
    if name == "run_pipeline":
        opts = {"denoise": True, "degibbs": "auto", "bias": True, "fix_gradients": True, "device": "cpu"}
        rec = args.get("recon") if not isinstance(args.get("recon"), list) else (args["recon"] or [None])[0]
        if rec == "csd":
            opts["csd"] = True
        if rec == "gqi":
            opts["gqi"] = True
        for m in args.get("micro") or []:
            if m in ("dki", "fwdti", "noddi"):
                opts["micro_" + m] = True
        if args.get("tractography"):
            opts.update(csd=True, track=50000, tractseg=True, tractometry=True)
        scans = args.get("scans") or []
        parts = ["preprocessing (denoising, Gibbs, bias, motion/eddy, tensor)"]
        if opts.get("csd"):
            parts.append("CSD fibre orientations")
        if opts.get("gqi"):
            parts.append("GQI")
        parts += [{"dki": "DKI", "fwdti": "free-water DTI", "noddi": "NODDI"}[m] for m in (args.get("micro") or []) if m in ("dki", "fwdti", "noddi")]
        if args.get("tractography"):
            parts.append("tractography, TractSeg bundles and tract profiles")
        for k in args.get("steps") or []:
            opts.update(STEP_WORDS[k][1])
            parts.append(STEP_WORDS[k][2])
        return {"title": "Process scans", "text": f"Process {('every scan' if scans == ['all'] else ', '.join(scans))}: " + "; ".join(parts) + ".",
                "request": {"scans": scans, "options": opts}}
    if name == "export_study":
        maps = args.get("maps", True)
        tables = args.get("tables", True)
        res = args.get("resolution_mm") or 2
        return {"title": "Export for analysis", "text": ("Maps in MNI space (%s mm) and " % res if maps else "") +
                ("CSV tables" if tables else "no tables") + " for the analysis sample, into workspace/export.",
                "request": {"sample": "analysis", "res": res, "do_maps": bool(maps), "do_tables": bool(tables)}}
    raise ValueError(f"{name} is not an action")


def preprocessed_series(out_dir):
    """(dwi, bval, bvec) of a scan's preprocessed series, or None."""
    for f in sorted(Path(out_dir).glob("PREPROCESSED/*_preproc.nii.gz")):
        stem = str(f)[: -len(".nii.gz")]
        if Path(stem + ".bval").exists() and Path(stem + ".bvec").exists():
            return str(f), stem + ".bval", stem + ".bvec"
    return None


def execute_action(ws, name: str, request: dict) -> dict:
    """Carry out an approved action (the GUI calls this after the user clicked Approve)."""
    if name == "run_pipeline":
        rows = _rows(ws)["rows"]
        scans = request.get("scans") or []
        if scans == ["all"]:
            scans = [r["scan"] for r in rows]
        found = [r["scan"] for r in (_find_scan(rows, s) for s in scans) if r]
        missing = [s for s in scans if _find_scan(rows, s) is None]
        if (request.get("options") or {}).get("skip_preproc"):       # needs an earlier preprocessing
            ok = [s for s in found if preprocessed_series(ws.out_dir(s))]
            missing += [f"{s} (not preprocessed yet)" for s in found if s not in ok]
            found = ok
        return {"queue": {"subjects": found, "options": request.get("options", {})}, "missing": missing}
    if name == "export_study":
        return {"export": request}
    raise ValueError(f"{name} is not an action")


# ----------------------------------------------------------------------------- the model
def _call_model(messages: list) -> dict:
    """One model turn → {"content", "tool_calls": [{"name", "arguments"}]} (the model knows the tools)."""
    from .assistant_local import available, chat_turn
    if not available():
        raise RuntimeError("the assistant's model is not installed: dmri-models install assistant")
    return chat_turn(messages)


RUN_WORDS = re.compile(r"\b(run|process|preprocess|analy[sz]e|analysis|reprocess)\b", re.I)


def named_measure(question: str, maps) -> str | None:
    """The one measure the question names, by abbreviation ("FA") or full name ("mean diffusivity"),
    or None. "mean" alone is not MD: "how much mean of FA" names FA."""
    from .glossary import MAPS
    found = set()
    for k in set(maps) | {"FA", "MD", "AD", "RD"}:
        full = (MAPS.get(k) or {}).get("name", "").split(" (")[0]
        if re.search(r"(?<![A-Za-z0-9])" + re.escape(k) + r"(?![A-Za-z0-9])", question, re.I) or \
                (len(full) > 6 and full.lower() in question.lower()):
            found.add(k)
    found = {k for k in found if not any(k != o and k in o for o in found)}   # "MK" inside "DKI MK"
    return found.pop() if len(found) == 1 else None


def _bundle_said(args: dict, question: str) -> dict:
    """Keep the model's bundle only as far as the question names it: no bundle named → the whole
    brain ("how much FA in this subject?"); a bundle named without a side → the bundle without its
    side, so dmriplat asks which ("how much is the FA of AF?")."""
    from .glossary import BUNDLES
    b = str(args.get("bundle") or "")
    if not b or _norm(b) in ("wholebrain", "brain"):
        return args
    q, qn = question.lower(), _norm(question)
    if is_autotrack(b):                                   # AutoTrack's long names
        if _norm(b) in qn:
            return args
        words, side = at_parts(b)
        said = {w for w in words if len(w) > 3 and w not in ("fasciculus", "tract")} & set(re.findall(r"[a-z]+", q))
        if not said and not (words & set(re.findall(r"[a-z]+", q))):
            abbrev = any(set(re.findall(r"[a-z]+", v.lower().split("—")[0])) & words - {"fasciculus", "fascicle", "tract"}
                         for k, v in BUNDLES.items() if re.search(r"(?<![A-Za-z])" + re.escape(k) + r"(?![a-z])", question))
            return args if abbrev else {**args, "bundle": "whole_brain"}
        if side and not re.search(r"\b(left|right)\b", q):
            return {**args, "bundle": "autotrack " + " ".join(sorted(words))}
        return args
    base = re.sub(r"_(left|right|l|r)$", "", b, flags=re.I)
    full = re.findall(r"[a-z]+", (BUNDLES.get(base) or "").lower().split("—")[0].split("(")[0])
    kw = set(full) - {"fascicle", "fasciculus", "tract", "radiation", "the", "of", "and"}
    words = set(re.findall(r"[a-z]+", q))
    named = _norm(b) in qn or re.search(r"(?<![A-Za-z0-9])" + re.escape(base) + r"(?![A-Za-z0-9])", question, re.I) \
        or (kw and kw <= words)
    if not named:
        return {**args, "bundle": "whole_brain"}
    if base != b and _norm(b) not in qn and not re.search(r"\b(left|right)\b", q):
        return {**args, "bundle": base}
    return args


def repair(name: str, args: dict, question: str, ws) -> tuple:
    """Fix what a small model often gets wrong, using the question's own words:
    a request to run/process scans the model did not map to a tool; a bundle given as the measure;
    a left/right or asymmetry view, or a grouping, that the question does not ask for."""
    args = dict(args or {})
    rows = _rows(ws)["rows"]
    named = [r["scan"] for r in rows if _norm(r["scan"]) in _norm(question)]
    no_pre = re.search(r"\b(without|no|skip|skipping|not)\b[^.?!]{0,20}\bpre-?process|already pre-?processed|analysis only", question, re.I)
    if name not in KNOWN and named and re.search(r"\b(show|display|open|see|view|visuali[sz]e)\b", question, re.I):
        item = bundle_in_question("", question, study_names(ws, rows)[0])    # "show tractography of AF"
        if item:
            name, args = "open_viewer", {"scan": named[0], "item": item}
    if no_pre and RUN_WORDS.search(question) and name not in ACT:     # "analyse it, it is already preprocessed"
        name = "unknown"
    if name not in KNOWN and (RUN_WORDS.search(question) or no_pre) and (named or re.search(r"\b(all|every)\b", question, re.I)):
        name, args = "run_pipeline", {"scans": named or ["all"]}
    if name == "run_pipeline" and IS_QUESTION.search(question) and not DO_WORDS.search(question) and not no_pre:
        name, args = "unknown", {}                     # "which atlas did you use for the connectome?" is not a request
    if name == "run_pipeline" and no_pre:
        args["preprocessing"] = False
    if name == "run_pipeline":
        steps = steps_named(question)
        if steps:
            args["steps"] = steps
            sc = args.get("scans") or []
            done = [r["scan"] for r in rows if sc == ["all"] or r["scan"] in sc]
            if done and not re.search(r"pre-?process|from scratch|from the start|again from raw", question, re.I) and \
                    all(preprocessed_series(ws.out_dir(x)) for x in done):
                args["preprocessing"] = False          # an analysis on scans already preprocessed: don't redo it
    odd_measure = name == "get_measure" and _norm(args.get("measure", "")) not in \
        {_norm(x) for x in study_names(ws, rows)[1] | {"FA", "MD", "AD", "RD"}}
    if odd_measure or name not in ("explain_term", "get_measure", "open_viewer", "plot_tract_profile", "run_pipeline",
                                   "export_study", "list_scans"):
        m = re.match(r"^\s*(what('s| is| are| does)?( an?| the)?|explain|define|tell me about|meaning of|what do you mean by|"
                     r"why do we need|how does)\s+(.+?)(\s+(mean|means|work|works|do|used for))?\s*\??\s*(\([^)]*\))?\s*\??$",
                     question, re.I)
        if m and "error" not in _explain(m.group(4)):          # "what is SIFT2?" read as a scan question
            name, args = "explain_term", {"term": m.group(4)}
    if name in ("get_measure", "plot_tract_profile") and args.get("measure"):
        said = named_measure(question, study_names(ws, rows)[1])
        if said and _norm(said) != _norm(args["measure"]):            # "how much mean of FA" → FA, not MD
            args["measure"] = said
        elif not said and str(args["measure"]).upper() in ("AD", "MD", "RD") and \
                not re.search(r"(?<![A-Za-z])" + args["measure"] + r"(?![A-Za-z])|diffusivity", question, re.I):
            args["measure"] = "FA"             # none named ("the average of AF?" read as AD/MD): FA
    if name == "get_measure":
        m = str(args.get("measure", ""))
        bundles, maps = study_names(ws, rows)
        kind, _ = resolve_bundle(m, bundles) if bundles and m else ("unknown", [])
        if kind in ("ok", "sides") and _norm(m) not in {_norm(x) for x in maps | {"FA", "MD", "AD", "RD"}}:
            if not args.get("bundle") or _norm(args.get("bundle")) in ("wholebrain", "brain"):
                args["bundle"] = m
            args["measure"] = "FA"
        args = {k: v for k, v in args.items() if k in ("scan", "measure", "bundle")}
        args = _bundle_said(args, question)
    if name == "plot_tract_profile":
        q = question.lower()
        if args.get("view") == "asym" and not re.search(r"asymmetr|lateral|one side|higher on", q):
            args.pop("view")
        if args.get("view") == "lr" and not re.search(r"\b(left|right|both|sides?|hemispheres?|vs|versus)\b", q):
            args.pop("view")
        gb = args.get("group_by")
        if gb and _norm(gb) not in _norm(q) and not re.search(r"\b(groups?|patients?|controls?|by)\b", q):
            args.pop("group_by")
    return name, args


def current_exchange(history: list) -> list:
    """The part of the conversation the model sees: the latest question (and what followed it).
    The small model was trained on one question at a time; earlier questions are left out, except
    when the latest message answers a question the assistant asked ("Which scan?" → "sub-003")."""
    users = [i for i, m in enumerate(history) if m.get("role") == "user"]
    if not users:
        return history
    i = users[-1]
    if i >= 2 and history[i - 1].get("role") == "assistant" and not history[i - 1].get("tool_calls") \
            and str(history[i - 1].get("content", "")).rstrip().endswith("?") and history[i - 2].get("role") == "user":
        q = history[i - 2]["content"] + " " + history[i]["content"]   # the question, completed by the answer
        return [{"role": "user", "content": q}] + history[i + 1:]
    return history[i:]


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.4g}" if abs(v) >= 1e-3 or v == 0 else f"{v:.3g}"
    return str(v)


def answer(name: str, args: dict, res: dict) -> str:
    """The reply to a reading tool, written by dmriplat from the result itself (the model chose the
    tool; numbers and explanations are copied, never paraphrased)."""
    if "error" in res:
        return f"I couldn't do that: {res['error']}."
    if name == "list_scans":
        n, st = res.get("count", 0), res.get("status", "all")
        verb = {"all": ("in the study", "in the study"), "processed": ("is processed", "are processed"),
                "needs_review": ("needs review", "need review"), "failed": ("failed", "failed"),
                "not_processed": ("is not processed yet", "are not processed yet")}.get(st, (st, st))
        if not n:
            return f"No scan {verb[0]}."
        return f"{n} scan{'s' if n != 1 else ''} {verb[0] if n == 1 else verb[1]}: {', '.join(res['scans'])}."
    if name == "get_scan_summary":
        flags = (res.get("qa_flags") or []) + (res.get("cohort_flags") or [])
        state = res.get("state")
        if state != "processed":
            extra = f" Last error: {res['last_error']}" if res.get("last_error") else ""
            return f"{res['scan']} is {state or 'not processed'}.{extra}"
        if flags:
            txt = f"{res['scan']} needs a look: " + "; ".join(flags) + "."
            if any("motion" in f.lower() or "displacement" in f.lower() or "translation" in f.lower() for f in flags):
                txt += " Strong head motion can blur the data and bias FA."
            if any("snr" in f.lower() for f in flags):
                txt += " Low signal-to-noise makes every measure noisier."
            return txt + " Open its QA report and decide in the Study tab whether to keep it."
        parts = [f"{k.replace('_', ' ')} {_fmt(res[k])}" for k in ("mean_fd_mm", "snr_b0", "FA_median_brain") if k in res]
        return f"{res['scan']} passed the quality checks" + (f" ({', '.join(parts)})" if parts else "") + "."
    if name == "get_measure":
        t = f"{res['measure']} of {res['scan']} in {res['bundle'].replace('whole_brain', 'the whole brain')}: {_fmt(res['value'])}."
        if "study_mean" in res:
            z = (res["value"] - res["study_mean"]) / res["study_sd"] if res.get("study_sd") else 0
            where = "close to" if abs(z) < 1 else ("above" if z > 0 else "below")
            t += (f" That is {where} the other {res['n_other_scans']} scans (mean {_fmt(res['study_mean'])}, "
                  f"SD {_fmt(res['study_sd'])}).")
            if abs(z) >= 2:
                t += " More than two SD away: check this scan's quality before interpreting it."
        return t
    if name == "explain_term":
        label = f"{res.get('name') or res['term']}" + (f" ({res['units']})" if res.get("units") else "")
        what = res.get("what", "")
        t = what if _norm(what[:len(label) + 2]).startswith(_norm(label)) else f"{label}: {what}"
        if res.get("typical"):
            t += f" Typical values: {res['typical']}"
        if res.get("reading"):
            t += f" Reading it: {res['reading']}"
        return t
    return json.dumps(res)


def _shown_text(name, args, res) -> str:
    if name == "open_viewer":
        return f"Opening {res.get('item')} of {res.get('scan')} in the Viewer tab."
    g = f", grouped by {args['group_by']}" if args.get("group_by") else ""
    v = {"lr": " (left and right)", "asym": " (left–right asymmetry)"}.get(args.get("view"), "")
    return f"Showing {args.get('metric')} along {args.get('bundle')}{v}{g} in the Tracts tab."


def with_scan(question: str, rows, selected=None) -> str:
    """Name the scan when the question means one without naming it: "run this subject" with a
    scan selected in the GUI, or any question in a study of one scan."""
    names = [r["scan"] for r in rows]
    q = _norm(question)
    if any(_norm(n) in q for n in names) or not names:
        return question
    refers = re.search(r"\b(this|that|it|current|selected|the subject|the scan)\b", question, re.I) or \
        (re.search(r"pre-?process", question, re.I) and not re.search(r"\b(scans|subjects|all|every|study)\b", question, re.I))
    if selected and selected in names and refers:
        return f"{question} ({selected})"
    if len(names) == 1 and not re.search(r"\b(scans|subjects|all|every|study)\b", question, re.I):
        return f"{question} ({names[0]})"
    return question


TABS = [   # "show the connectome" opens a GUI tab: (tab, words, name on screen)
    ("connectome", r"connectom|connectivity", "Connectome"),
    ("qa", r"\bqa\b|\bqc\b|quality (report|check)", "QA report"),
    ("jobs", r"\bjobs?\b|progress|queue", "Jobs"),
    ("bundles", r"^(all |the |segmented |every )*(bundles|tracts)( list| tab)?$", "Bundles"),
    ("study", r"^(the )?study( tab| table)?$|all (the )?(scans|subjects) (table|list)", "Study"),
    ("export", r"export (tab|page)", "Export"),
]


def tab_request(question: str):
    """A request to show a whole tab ("show connectome", "open the QA report") → (tab, label) or None."""
    q = re.sub(r"\s*\([^)]*\)\s*$", "", question.strip()).rstrip("?.! ")
    m = re.match(r"^(please |can you |could you )?(show|open|display|see|view|go to)( me)?\s+(.*)$", q, re.I)
    if not m:
        return None
    rest = m.group(4).strip().lower()
    rest = re.sub(r"^(the|a|my)\s+", "", rest)
    rest = re.sub(r"\s+(of|for)\s+(this|the|that)\s+(subject|scan)$", "", rest)
    for tab, rx, label in TABS:
        if re.search(rx, rest, re.I) and not re.search(r"\b[A-Z]{2,4}_(left|right)\b", m.group(4)):
            return tab, label
    return None


IS_QUESTION = re.compile(r"^\s*(which|what|how|did|does|do|is|are|was|were|where|when|tell me|show me what)\b|\?\s*(\([^)]*\))?\s*$", re.I)
DO_WORDS = re.compile(r"\b(run|process|compute|start|redo|perform|calculate|make|build|generate|create|launch)\b", re.I)
CONN_WORDS = re.compile(r"connectom|atlas|parcellat|\bnodes?\b|connectivity|sift|streamlines|global efficiency|modularity|"
                        r"path length|clustering|density", re.I)
CONN_MEASURES = [("global efficiency", "global_efficiency", "{:.3f}"), ("modularity", "modularity_Q", "{:.3f}"),
                 ("modules", "n_modules", "{}"), ("density", "density", "{:.3f}"), ("path length", "characteristic_path_length", "{:.2f}"),
                 ("clustering", "mean_clustering", "{:.4f}"), ("streamlines assigned", "assigned_streamline_fraction", "{:.1%}")]


def connectome_answer(ws, question: str, scan: str | None):
    """A question about a scan's connectome ("which atlas was used?", "what is the modularity?"),
    answered from its CONNECTOME/connectome.json; None if the question is not one, or asks to run."""
    q = re.sub(r"\s*\([^)]*\)\s*$", "", question)
    if not (CONN_WORDS.search(q) and IS_QUESTION.search(question)) or DO_WORDS.search(q) or not scan:
        return None
    if re.search(r"\b(mean|means|meaning|define|definition|explain)\b", q, re.I) or \
            not re.search(r"\b(which|used|use|this|my|the|value|did|was|were|have|has|how many|how much|of sub|for sub|its)\b|sub-", q, re.I):
        return None                                   # "what is a connectome?" is for the glossary
    r = _find_scan(_rows(ws)["rows"], scan)
    if not r:
        return None
    cj = Path(ws.out_dir(r["scan"])) / "CONNECTOME" / "connectome.json"
    if not cj.exists():
        return f"{r['scan']} has no connectome yet. Ask “run connectome analysis” to compute one (you approve it first)."
    c = json.loads(cj.read_text(encoding="utf-8"))
    at = c.get("atlases") or {}
    asked = [(lab, key, f) for lab, key, f in CONN_MEASURES if re.search(lab.split()[0][:7], q, re.I)]
    if asked:
        lines = [f"{a}: " + ", ".join(f"{lab} " + (f.format(g[key]) if isinstance(g.get(key), (int, float)) else "–")
                                       for lab, key, f in asked) for a, g in at.items()]
        return f"Connectome of {r['scan']} — " + "; ".join(lines) + "."
    t, sift, par = c.get("tracking") or {}, c.get("sift2") or {}, c.get("parameters") or {}
    names = ", ".join(f"{a} ({g.get('nodes', '?')} regions)" for a, g in at.items()) or "none recorded"
    txt = f"The connectome of {r['scan']} used {'this atlas' if len(at) == 1 else 'these atlases'}: {names}."
    if t:
        txt += f" Tracking: {t.get('streamlines', '?'):,} streamlines" + (f" seeded at the {par['seeding']}" if par.get("seeding") else "") + \
               (f" ({c['route']})" if c.get("route") else "") + "."
    if sift:
        txt += " Edges are SIFT2-weighted."
    return txt + " The Connectome tab shows the matrices and graph measures."


def chat(ws, history: list, selected: str | None = None) -> dict:
    """Continue the conversation. ``history``: [{"role": "user"|"assistant"|"tool", ...}] as the
    GUI keeps it. Returns {"messages": new messages to append, "actions": GUI actions,
    "proposal": an action waiting for approval, or None}."""
    cur = [dict(m) for m in current_exchange(history)]
    for m in reversed(cur):                                 # "run this subject" → "run this subject (sub-01)"
        if m.get("role") == "user":
            m["content"] = with_scan(m["content"], _rows(ws)["rows"], selected)
            break
    msgs = [{"role": "system", "content": SYSTEM + context(ws)}] + cur
    new, actions = [], []
    t0 = time.time()
    last = next((m["content"] for m in reversed(cur) if m.get("role") == "user"), "")
    rows0 = _rows(ws)["rows"]
    sc0 = next((x["scan"] for x in rows0 if _norm(x["scan"]) in _norm(last)), None) or selected or \
        (rows0[0]["scan"] if len(rows0) == 1 else None)
    ans = connectome_answer(ws, last, sc0)
    if ans:                                                 # read from the connectome's own record
        new.append({"role": "assistant", "content": ans})
        return {"messages": new, "actions": actions, "proposal": None, "seconds": round(time.time() - t0, 1)}
    tab = tab_request(last)
    if tab:                                                 # a whole tab: no model needed
        rows = _rows(ws)["rows"]
        sc = next((r["scan"] for r in rows if _norm(r["scan"]) in _norm(last)), None) or selected
        actions.append({"action": "open_tab", "tab": tab[0], "scan": sc})
        new.append({"role": "assistant", "content": f"Opening the {tab[1]} tab" + (f" for {sc}." if sc and tab[0] in
                    ("connectome", "qa", "bundles") else ".")})
        return {"messages": new, "actions": actions, "proposal": None, "seconds": round(time.time() - t0, 1)}
    for _ in range(MAX_ROUNDS):
        out = _call_model(msgs + new)
        calls = out["tool_calls"]
        if not calls:
            question = next((m["content"] for m in reversed(msgs) if m.get("role") == "user"), "")
            fix = repair("", {}, question, ws)
            if fix[0] in ACT:                             # a plain "run sub-01" the model only talked about
                calls = [{"name": fix[0], "arguments": fix[1]}]
            else:
                new.append({"role": "assistant", "content": out["content"].strip()})
                break
        call = calls[0]                                   # one tool at a time keeps small models on track
        name, args = call["name"], call.get("arguments") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = {}
        question = next((m["content"] for m in reversed(msgs) if m.get("role") == "user"), "")
        name, args = repair(name, args, question, ws)
        if name not in KNOWN:                             # the model made up a tool: refuse plainly
            new.append({"role": "assistant", "content": "I didn't understand that as something I can do (list scans, explain "
                        "terms, look up measures, show maps, plot tract profiles, propose processing or an export). "
                        + examples(ws)})
            break
        if name in ("open_viewer", "get_measure", "plot_tract_profile"):     # bundle names checked by dmriplat
            key = "item" if name == "open_viewer" else "bundle"
            val = str(args.get(key) or "")
            if not val or val.lower() in ("none", "null", "tractography", "bundle", "tract"):   # nothing usable named
                val = bundle_in_question("", question, study_names(ws)[0])
                if not val and name == "open_viewer":
                    new.append({"role": "assistant", "content": "What should I show: a map (FA, MD…) or a bundle (for example AF_left)?"})
                    break
            _, maps = study_names(ws)
            is_map = name == "open_viewer" and (_norm(val).removesuffix("map") in {_norm(m) for m in maps | {"FA", "MD", "AD", "RD"}})
            bundles, _ = study_names(ws)
            if val and bundles and not is_map and _norm(val) not in ("wholebrain", "brain"):
                val = bundle_in_question(val, question, bundles)
                kind, got = resolve_bundle(val, bundles, history[-1].get("content", "") if history else "")
                if kind == "ok":
                    args[key] = got
                elif kind == "sides" and name == "plot_tract_profile" and not args.get("view"):
                    args.update({key: got[0], "view": "lr"})          # both sides, side by side
                elif kind == "sides":
                    new.append({"role": "assistant", "content": f"Which side: {got[0]} or {got[1]}?"})
                    break
                elif got and val.startswith("autotrack "):                # several AutoTrack parts match
                    new.append({"role": "assistant", "content": "AutoTrack has several: " + ", ".join(got) + ". Which one?"})
                    break
                else:
                    new.append({"role": "assistant", "content": f"I don't know a bundle called “{val}” in this study"
                                + (f" (similar: {', '.join(got)})." if got else ".") + " " + examples(ws)})
                    break
        new.append({"role": "assistant", "content": out["content"] or "", "tool_calls": [{"type": "function",
                    "function": {"name": name, "arguments": args}}]})
        if name in ACT:
            try:
                prop = describe_action(name, args)
            except ValueError as exc:
                new.append({"role": "tool", "content": json.dumps({"error": str(exc)})})
                continue
            prop["tool"] = name
            return {"messages": new, "actions": actions, "proposal": prop, "seconds": round(time.time() - t0, 1)}
        if name in UI:
            if name == "open_viewer":
                r = _find_scan(_rows(ws)["rows"], args.get("scan", ""))
                res = {"shown": bool(r), "scan": r["scan"] if r else None, "item": args.get("item")} if r else \
                    {"error": f"no scan {args.get('scan')!r} in this study"}
            else:
                res = {"shown": True, **args}
            new.append({"role": "tool", "content": json.dumps(res)})
            if "error" in res:
                new.append({"role": "assistant", "content": f"I couldn't find that: {res['error']}."})
            else:
                actions.append({"action": name, **{k: v for k, v in res.items() if k != "shown"}, **({} if name != "plot_tract_profile" else args)})
                new.append({"role": "assistant", "content": _shown_text(name, args, res)})
            break
        try:
            res = run_tool(ws, name, args)
        except Exception as exc:  # reported to the user
            res = {"error": f"{type(exc).__name__}: {exc}"}
        new.append({"role": "tool", "content": json.dumps(res, default=str)[:6000]})
        new.append({"role": "assistant", "content": answer(name, args, res)})
        break                                               # dmriplat writes the answer: no invented numbers
    else:
        new.append({"role": "assistant", "content": "I could not finish this in a few steps; please ask more specifically."})
    return {"messages": new, "actions": actions, "proposal": None, "seconds": round(time.time() - t0, 1)}

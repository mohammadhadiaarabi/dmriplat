"""The dmriplat assistant: a chat in the GUI that answers questions about the study and runs
dmriplat's own functions, through a language model that runs locally (or on a lab server).

dmriplat ships no model. It talks to any server with the Ollama chat API or the OpenAI chat
API (Ollama, LM Studio, llama.cpp server, vLLM). Recommended: Gemma 4 E2B with Ollama
(``ollama pull gemma4:e2b``, 4.6 GB; about 5.4 GB of memory while answering), which chose the
right dmriplat function in 15.5 of 16 test requests on an 8 GB machine without a GPU.

What the model can do is limited to the tools below. Reading tools run at once; the tools that
start work (``run_pipeline``, ``export_study``) only *propose*: the GUI shows the exact request
and the user approves it with a click. The model never sees files, a shell or the network.
Numbers in answers come from tool results; terms are explained from dmriplat's glossary.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULTS = {"api": "ollama", "url": "http://127.0.0.1:11434", "model": "gemma4:e2b", "tool_schema": True}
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
ACT = {"run_pipeline", "export_study"}          # need the user's approval
UI = {"open_viewer", "plot_tract_profile"}       # done by the GUI


# ----------------------------------------------------------------------------- settings
def settings(ws) -> dict:
    s = dict(DEFAULTS)
    s.update(ws.get().get("assistant") or {})
    return s


def save_settings(ws, upd: dict) -> dict:
    keep = {k: upd[k] for k in DEFAULTS if k in upd}
    if "api" in keep and keep["api"] not in ("ollama", "openai"):
        raise ValueError("api must be 'ollama' or 'openai'")
    ws.update(lambda d: d.setdefault("assistant", {}).update(keep))
    return settings(ws)


def memory_gb() -> float | None:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    except (ValueError, OSError, AttributeError):
        return None


def recommended_model(mem_gb: float | None) -> dict:
    if mem_gb is None or mem_gb < 12:
        return {"model": "gemma4:e2b", "download_gb": 4.6, "why": "fits an 8 GB computer (about 5.4 GB while answering)"}
    if mem_gb < 28:
        return {"model": "gemma4:e4b", "download_gb": 6.6, "why": "better answers; needs about 8 GB free"}
    return {"model": "gemma4:26b", "download_gb": 18, "why": "much better explanations on a 32 GB+ machine"}


def _http(url, body=None, timeout=300):
    req = urllib.request.Request(url, json.dumps(body).encode() if body is not None else None,
                                 {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())


def status(ws) -> dict:
    """Settings, whether the model server answers, its models, and a recommendation."""
    s = settings(ws)
    mem = memory_gb()
    out = {"settings": s, "memory_gb": None if mem is None else round(mem, 1), "recommended": recommended_model(mem),
           "reachable": False, "models": [], "model_installed": False}
    try:
        if s["api"] == "ollama":
            out["models"] = [m["name"] for m in _http(s["url"].rstrip("/") + "/api/tags", timeout=4).get("models", [])]
        else:
            out["models"] = [m["id"] for m in _http(s["url"].rstrip("/") + "/v1/models", timeout=4).get("data", [])]
        out["reachable"] = True
        out["model_installed"] = any(m == s["model"] or m.split(":")[0] == s["model"] or m == s["model"] + ":latest"
                                     for m in out["models"])
    except (urllib.error.URLError, OSError, ValueError) as exc:
        out["error"] = str(exc)
    return out


# ----------------------------------------------------------------------------- study context and tools
def _rows(ws):
    from .cohort import cohort
    return cohort(ws)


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
    bundles, maps = set(), set()
    from .export import scan_maps
    from .tract_cohort import _sources, read_profiles_ok, _profile_file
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
        if bundles and maps:
            break
    scan_list = ", ".join(scans) if len(scans) <= 40 else f"{scans[0]} to {scans[-1]}"
    return (f"\nStudy context: {len(scans)} scans: {scan_list}. Participant columns: {colstr}. "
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
    for k, v in STEPS.items():
        if _norm(k) == n or n in _norm(k):
            return {"term": k, "what": v}
    for k, v in EXTRA_TERMS.items():
        if _norm(k) == n or n in [_norm(a) for a in v[0]]:
            return {"term": k, "what": v[1]}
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


# ----------------------------------------------------------------------------- proposals (need approval)
def describe_action(name: str, args: dict) -> dict:
    """What an action would do, in plain words, plus the exact request dmriplat will send."""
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


def execute_action(ws, name: str, request: dict) -> dict:
    """Carry out an approved action (the GUI calls this after the user clicked Approve)."""
    if name == "run_pipeline":
        rows = _rows(ws)["rows"]
        scans = request.get("scans") or []
        if scans == ["all"]:
            scans = [r["scan"] for r in rows]
        found = [r["scan"] for r in (_find_scan(rows, s) for s in scans) if r]
        missing = [s for s in scans if _find_scan(rows, s) is None]
        return {"queue": {"subjects": found, "options": request.get("options", {})}, "missing": missing}
    if name == "export_study":
        return {"export": request}
    raise ValueError(f"{name} is not an action")


# ----------------------------------------------------------------------------- the model
def _call_model(s: dict, messages: list, with_tools: bool = True) -> dict:
    """One model turn → {"content", "tool_calls": [{"name", "arguments"}]}."""
    if s["api"] == "ollama":
        body = {"model": s["model"], "messages": messages, "stream": False, "think": False,
                "options": {"temperature": 0, "num_ctx": 8192}}
        if with_tools and s.get("tool_schema", True):
            body["tools"] = TOOLS
        r = _http(s["url"].rstrip("/") + "/api/chat", body)
        m = r.get("message") or {}
        calls = [{"name": c["function"]["name"], "arguments": c["function"].get("arguments") or {}} for c in m.get("tool_calls") or []]
        return {"content": m.get("content", ""), "tool_calls": calls}
    body = {"model": s["model"], "messages": [_to_openai(x) for x in messages], "temperature": 0}
    if with_tools and s.get("tool_schema", True):
        body["tools"] = TOOLS
    r = _http(s["url"].rstrip("/") + "/v1/chat/completions", body)
    m = (r.get("choices") or [{}])[0].get("message") or {}
    calls = []
    for c in m.get("tool_calls") or []:
        a = c["function"].get("arguments") or "{}"
        try:
            a = json.loads(a) if isinstance(a, str) else a
        except ValueError:
            a = {}
        calls.append({"name": c["function"]["name"], "arguments": a, "id": c.get("id")})
    return {"content": m.get("content") or "", "tool_calls": calls}


def _to_openai(m: dict) -> dict:
    if m.get("role") == "assistant" and m.get("tool_calls"):
        return {"role": "assistant", "content": m.get("content") or "", "tool_calls": [
            {"id": f"call_{i}", "type": "function", "function": {"name": c["function"]["name"],
                                                                "arguments": json.dumps(c["function"].get("arguments") or {})}}
            for i, c in enumerate(m["tool_calls"])]}
    if m.get("role") == "tool":
        return {"role": "tool", "content": m["content"], "tool_call_id": m.get("tool_call_id", "call_0")}
    return {"role": m["role"], "content": m.get("content", "")}


def chat(ws, history: list) -> dict:
    """Continue the conversation. ``history``: [{"role": "user"|"assistant"|"tool", ...}] as the
    GUI keeps it. Returns {"messages": new messages to append, "actions": GUI actions,
    "proposal": an action waiting for approval, or None}."""
    s = settings(ws)
    msgs = [{"role": "system", "content": SYSTEM + context(ws)}] + history
    new, actions = [], []
    t0 = time.time()
    for _ in range(MAX_ROUNDS):
        out = _call_model(s, msgs + new)
        calls = out["tool_calls"]
        if not calls:
            new.append({"role": "assistant", "content": out["content"].strip()})
            break
        call = calls[0]                                   # one tool at a time keeps small models on track
        name, args = call["name"], call.get("arguments") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = {}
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
            if "error" not in res:
                actions.append({"action": name, **{k: v for k, v in res.items() if k != "shown"}, **({} if name != "plot_tract_profile" else args)})
            new.append({"role": "tool", "content": json.dumps(res)})
            continue
        try:
            res = run_tool(ws, name, args)
        except Exception as exc:  # reported to the model, which tells the user
            res = {"error": f"{type(exc).__name__}: {exc}"}
        new.append({"role": "tool", "content": json.dumps(res, default=str)[:6000]})
    else:
        new.append({"role": "assistant", "content": "I could not finish this in a few steps; please ask more specifically."})
    return {"messages": new, "actions": actions, "proposal": None, "seconds": round(time.time() - t0, 1)}

"""Interactive, self-contained HTML QA report.

Everything is embedded in one file (no internet needed, opens in any recent browser and in the
GUI's QA tab):

* acquisition summary and the advice for this acquisition (single-/multi-shell, what it supports);
* every check, filterable to those that need attention;
* a linked three-plane viewer (FA, MD, colour FA, b0, microstructure maps, tissue map, brain-mask
  outline and every parcellation, with region names on hover);
* interactive charts: head motion and framewise displacement, slice dropouts, per-volume tensor
  residual, tract profiles (any bundle × metric), connectome matrices with node names, cerebellar
  bundle counts;
* sortable tables (cerebellar bundles, Markov bundles, AutoTrack, nodal measures);
* every figure of the PDF report, grouped by topic, click to enlarge.
"""

from __future__ import annotations

import base64
import gzip
import html
import json
import time
from pathlib import Path

import nibabel as nib
import numpy as np

SECTIONS = [("quality", "Data quality"), ("models", "Models"), ("tracts", "Tracts & bundles"),
            ("connectome", "Anatomy & connectome"), ("cerebellum", "Cerebellum")]
_PAGE_SECTION = [("Structural connectome", "connectome"), ("Cerebell", "cerebellum"), ("Brain regions", "connectome"), ("Fibre clusters", "tracts"), ("Markov connectome", "connectome"), ("T1:", "connectome"),
                 ("connectome", "connectome"), ("Microstructure", "models"), ("CSD", "models"),
                 ("q-sampling", "models"), ("tractograph", "tracts"), ("TractSeg", "tracts"), ("profiles", "tracts"),
                 ("Markov", "tracts"), ("bundle tracking", "tracts"), ("Gradient", "quality"), ("Noise", "quality"),
                 ("Gibbs", "quality"), ("distortion", "quality"), ("motion", "quality"), ("Bias", "quality"),
                 ("Tensor", "quality")]


def _section_of(title: str) -> str:
    for key, sec in _PAGE_SECTION:
        if key.lower() in title.lower():
            return sec
    return "quality"


def _b64gz(a: np.ndarray) -> str:
    return base64.b64encode(gzip.compress(np.ascontiguousarray(a).tobytes(order="F"), 6)).decode()


def _tsv(path) -> list[list[str]]:
    try:
        return [ln.split("\t") for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    except OSError:
        return []


def _num(x):
    try:
        v = float(x)
        return None if not np.isfinite(v) else (int(v) if v.is_integer() and abs(v) < 1e12 else round(v, 6))
    except (TypeError, ValueError):
        return x


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


# ----------------------------------------------------------------------------- viewer volumes
def _names_from_tsv(path) -> dict:
    rows = _tsv(path)
    if not rows:
        return {}
    h = rows[0]
    try:
        i, n = h.index("index"), h.index("name")
    except ValueError:
        return {}
    return {int(r[i]): r[n] for r in rows[1:] if len(r) > max(i, n) and r[i].isdigit()}


def _viewer(ctx) -> dict | None:
    img, fit, mask, grad, data = ctx["img"], ctx["fit"], ctx["mask"], ctx["grad"], ctx["data"]
    steps = ctx["summary"]["steps"]
    aff = img.affine
    ref = nib.as_closest_canonical(nib.Nifti1Image(np.zeros(img.shape[:3], np.uint8), aff))

    def canon(a, affine=aff):
        return np.asarray(nib.as_closest_canonical(nib.Nifti1Image(np.asarray(a), affine)).dataobj)

    m = canon(mask.astype(np.uint8)) > 0
    if not m.any():
        return None
    idx = np.argwhere(m)
    lo = np.maximum(idx.min(0) - 2, 0)
    hi = np.minimum(idx.max(0) + 3, m.shape)
    crop = tuple(slice(a, b) for a, b in zip(lo, hi))
    vols = []

    def gray(name, a, vmin, vmax, cmap="gray", unit=""):
        a = np.asarray(a, np.float32)[crop]
        q = np.clip((a - vmin) / max(vmax - vmin, 1e-12) * 255, 0, 255)
        q[~np.isfinite(q)] = 0
        vols.append({"name": name, "kind": "gray", "cmap": cmap, "min": float(vmin), "max": float(vmax),
                     "unit": unit, "data": _b64gz(q.astype(np.uint8))})

    def rgb(name, a):
        a = np.clip(np.asarray(a, np.float32)[crop], 0, 1)
        vols.append({"name": name, "kind": "rgb", "data": _b64gz((a * 255).astype(np.uint8).transpose(3, 0, 1, 2))})

    b0 = data[..., grad.is_b0].mean(-1) if grad.is_b0.any() else data[..., 0]
    cb0 = canon(b0)
    gray("mean b0", cb0, 0, float(np.percentile(cb0[m], 99.5)))
    gray("FA", canon(fit.fa * mask), 0, 1)
    gray("MD", canon(fit.md * mask) * 1000, 0, 3, "viridis", "µm²/ms")
    rgb("colour FA", np.clip(canon(fit.colour_fa(aff) * 1.6), 0, 1))
    micro = steps.get("micro") or {}
    from .qa import MICRO_DISPLAY
    for k, title, (vlo, vhi), cm in MICRO_DISPLAY:
        if k in micro and k not in ("DTI_FA", "DTI_MD") and Path(micro[k]).exists():
            mi = nib.load(micro[k])
            a = np.asarray(nib.as_closest_canonical(mi).dataobj, np.float32)
            if a.shape[:3] == m.shape:
                gray(title, a * (1000 if k.endswith("MD") else 1), vlo, vhi, "viridis" if "MD" in k else "gray")
    fod = steps.get("fod") or {}
    if fod.get("tissue_rgb") and Path(fod["tissue_rgb"]).exists():
        t = np.asarray(nib.as_closest_canonical(nib.load(fod["tissue_rgb"])).dataobj, np.float32)
        if t.shape[:3] == m.shape:
            rgb("tissues (CSF red, GM green, WM blue)", t)
    vols.append({"name": "brain mask", "kind": "mask", "data": _b64gz(m[crop].astype(np.uint8))})

    # parcellations: stored on the T1 grid with a DWI-world header; resample to the DWI grid
    from nibabel.processing import resample_from_to
    labels = []
    con = steps.get("connectome") or {}
    if con.get("dir"):
        T = Path(con["dir"]) / "T1"
        for f in sorted(T.glob("T1w_atlas-*_space-dwi.nii.gz")):
            a = f.name[len("T1w_atlas-"):-len("_space-dwi.nii.gz")]
            labels.append((a, f, _names_from_tsv(Path(con["dir"]) / a / "nodes.tsv")))
    cb = steps.get("cerebellum") or {}
    if cb.get("dir"):
        D = Path(cb["dir"])
        for f in sorted(D.glob("T1w_cerebellum-*_space-dwi.nii.gz")):
            a = f.name[len("T1w_cerebellum-"):-len("_space-dwi.nii.gz")]
            labels.append((f"cerebellum {a}", f, _names_from_tsv(D / f"cerebellum-{a}_nodes.tsv")))
    for name, f, names in labels:
        try:
            L = resample_from_to(nib.load(str(f)), (img.shape[:3], aff), order=0)
            a = canon(np.asarray(L.dataobj).astype(np.int32))[crop]
        except Exception:
            continue
        ids = np.unique(a[a > 0])
        if not len(ids):
            continue
        vols.append({"name": name, "kind": "label", "data": _b64gz(a.astype(np.uint16)),
                     "names": {int(i): names.get(int(i), f"label {int(i)}") for i in ids}})
    zooms = [float(z) for z in ref.header.get_zooms()[:3]]
    return {"dims": [int(hi[i] - lo[i]) for i in range(3)], "voxel_mm": zooms, "volumes": vols}


# ----------------------------------------------------------------------------- data blocks
def _motion(ctx):
    steps = ctx["summary"]["steps"]
    e = steps.get("eddy") or {}
    rows = _tsv(e.get("params", ""))
    if len(rows) < 2:
        return None
    h = rows[0]
    cols = {k: [_num(r[h.index(k)]) for r in rows[1:]] for k in h if k in
            ("volume", "bval", "tx_mm", "ty_mm", "tz_mm", "rx_deg", "ry_deg", "rz_deg", "framewise_displacement_mm")}
    ol = _tsv(e.get("outliers", ""))
    out = []
    if len(ol) > 1 and "volume" in ol[0] and "slice" in ol[0]:
        iv, isl = ol[0].index("volume"), ol[0].index("slice")
        out = [[int(float(r[iv])), int(float(r[isl]))] for r in ol[1:] if len(r) > max(iv, isl)]
    return {"cols": cols, "outliers": out, "slices": int(ctx["img"].shape[2]), "summary": ctx["eddy"].get("motion", {})}


def _residual(ctx):
    t = ctx["tensor"]
    vr = t.get("volume_residual") or []
    if not vr:
        return None
    vi = t.get("volume_indices") or list(range(len(vr)))
    b = ctx["grad"].bvals
    return {"volume": vi, "residual": [round(float(x), 5) for x in vr], "b": [float(b[i]) for i in vi]}


def _profiles(ctx):
    steps = ctx["summary"]["steps"]
    runs = {}
    srcs = [(k, v.get("profiles") or str(Path(v["dir"]) / "profiles.tsv")) for k, v in (steps.get("tractometry") or {}).items()]
    mk = steps.get("markov") or {}
    for kind in mk.get("sources", []):
        srcs.append((f"markov_{kind}", str(Path(mk["dir"]) / kind / "profiles.tsv")))
    for name, f in srcs:
        rows = _tsv(f)
        if len(rows) < 2:
            continue
        h = rows[0]
        ib, i_n, im, iv = (h.index(c) for c in ("bundle", "node", "metric", "value"))
        iok = h.index("ok") if "ok" in h else None
        d = {}
        for r in rows[1:]:
            if len(r) <= iv:
                continue
            v = _num(r[iv]) if r[iv] != "" else None
            if iok is not None and len(r) > iok and r[iok] == "0":
                v = None
            arr = d.setdefault(r[ib], {}).setdefault(r[im], [])
            node = int(r[i_n])
            while len(arr) <= node:
                arr.append(None)
            arr[node] = v if not isinstance(v, float) else float(f"{v:.5g}")
        if d:
            mets = sorted({m for b in d.values() for m in b})
            runs[name] = {"bundles": d, "metrics": mets}
    return runs or None


def _connectomes(ctx):
    steps = ctx["summary"]["steps"]
    c = steps.get("connectome") or {}
    out = {}
    if c.get("dir"):
        try:
            summ = json.loads(Path(c["summary"]).read_text(encoding="utf-8"))
        except (OSError, ValueError, KeyError):
            summ = {}
        for a in c.get("atlases", []):
            d = Path(c["dir"]) / a
            f = d / "connectome_sift2.txt"
            if not f.exists():
                f = d / "connectome_count.txt"
            if not f.exists():
                continue
            W = np.loadtxt(f)
            names = _names_from_tsv(d / "nodes.tsv")
            nodes = [names.get(i + 1, str(i + 1)) for i in range(W.shape[0])]
            iu = np.argwhere(np.triu(W, 1) > 0)
            g = (summ.get("atlases") or {}).get(a, {})
            out[a] = {"kind": "SIFT2 weight" if f.name.endswith("sift2.txt") else "streamlines", "names": nodes,
                      "edges": [[int(i), int(j), float(f"{W[i, j]:.4g}")] for i, j in iu],
                      "graph": {k: g.get(k) for k in ("density", "global_efficiency", "characteristic_path_length",
                                                      "mean_clustering", "modularity_Q", "n_modules") if k in g},
                      "outside": g.get("nodes_outside_dwi_coverage", [])}
    cb = steps.get("cerebellum") or {}
    if cb.get("dir"):
        for d in sorted(Path(cb["dir"]).glob("connectome_*+*")):
            f = d / "connectome_count.txt"
            if not f.exists():
                continue
            W = np.loadtxt(f)
            names = _names_from_tsv(d / "nodes.tsv")
            nodes = [names.get(i + 1, str(i + 1)) for i in range(W.shape[0])]
            iu = np.argwhere(np.triu(W, 1) > 0)
            out[f"cerebellum {d.name[len('connectome_'):]}"] = {
                "kind": "streamlines", "names": nodes, "edges": [[int(i), int(j), float(W[i, j])] for i, j in iu],
                "graph": {}, "outside": []}
    return out or None


def _tables(ctx):
    steps = ctx["summary"]["steps"]
    tabs = []

    def add(section, title, path, note=""):
        rows = _tsv(path)
        if len(rows) > 1:
            tabs.append({"section": section, "title": title, "columns": rows[0],
                         "rows": [[_num(x) if x != "" else "" for x in r] for r in rows[1:]], "note": note})
    cb = steps.get("cerebellum") or {}
    if cb.get("dir"):
        add("cerebellum", "Cerebellar tracts", Path(cb["dir"]) / "cerebellar_bundles.tsv",
            "Streamlines per atlas bundle; a flag marks bundles to check (under 20 streamlines or under a fifth of the "
            "other side).")
    rg = steps.get("regions") or {}
    if rg.get("dir"):
        rows = _tsv(Path(rg["dir"]) / "regions.tsv")
        if len(rows) > 1:
            keep = [i for i, c in enumerate(rows[0]) if c == "region" or c.startswith("mean_")]
            tabs.append({"section": "connectome", "title": "Brain regions: average of each map (SynthSeg on the b0 image)",
                         "columns": [rows[0][i].replace("mean_", "") for i in keep],
                         "rows": [[_num(r[i]) if r[i] != "" else "" for i in keep] for r in rows[1:]],
                         "note": "Use these averages, not region volumes: volumes from a b0 image are biased. Research use only."})
    fc = steps.get("clusters") or {}
    if fc.get("dir"):
        rows = _tsv(Path(fc["dir"]) / "tracts.tsv")
        if len(rows) > 1:
            tabs.append({"section": "tracts", "title": "Fibre clusters: streamlines and average of each map (TractCloud)",
                         "columns": [c.replace("mean_length_mm", "length (mm)").replace("volume_ml", "volume (ml)").replace("mean_", "") for c in rows[0]],
                         "rows": [[x if j in (0, 1, 2) or x == "" else _num(x) for j, x in enumerate(r)] for r in rows[1:]],
                         "note": "Streamline counts depend on the tracking; compare the averages. Empty: fewer than 10 streamlines."})
    mk = steps.get("markov") or {}
    for kind in mk.get("sources", []):
        add("tracts", f"Markov bundles ({kind})", Path(mk["dir"]) / kind / "bundles.tsv",
            "Expected streamlines per seed, length, volume and agreement with the reference streamlines.")
    for name, t in (steps.get("autotrack") or {}).items():
        add("tracts", f"AutoTrack bundles ({name})", t.get("stats", ""))
    c = steps.get("connectome") or {}
    for a in c.get("atlases", []):
        add("connectome", f"Nodal measures — {a}", Path(c["dir"]) / a / "nodal_measures.tsv")
    return tabs


def _advice(ctx):
    steps = ctx["summary"]["steps"]
    if isinstance(steps.get("advice"), dict):
        return steps["advice"]
    try:
        from .advisor import advise
        sdc = ctx["sdc"] or {}
        ref = str(sdc.get("reference", "")).lower()
        has_t1 = bool((steps.get("connectome") or {}).get("dir") and (Path(steps["connectome"]["dir"]) / "T1").exists()) \
            or "t1" in ref or bool(steps.get("cerebellum"))
        return advise(ctx["grad"].bvals, ctx["grad"].bvecs, voxel_mm=[float(z) for z in ctx["img"].header.get_zooms()[:3]],
                      has_reverse="reverse" in ref, has_fieldmap=steps.get("sdc", {}).get("route") == "fieldmap",
                      has_t1=has_t1)
    except Exception as exc:  # advice must never break the report
        return {"error": str(exc)}


def _methods(ctx):
    from .methods import build_methods
    m = build_methods(ctx["out_dir"], ctx["summary"])
    return {"html": m["html"], "text": m["text"], "markdown": m["markdown"]}


def _glossary(ctx):
    from .glossary import BUNDLES, MAPS, STEPS, map_entry
    V = ctx.get("_viewer_names") or []
    maps = {n: map_entry(n) for n in V if map_entry(n)}
    return {"maps": maps, "bundles": BUNDLES, "steps": STEPS, "all_maps": MAPS}


def _meta(ctx):
    imp, s = ctx["import"], ctx["summary"]
    im, acq = imp.get("image", {}), imp.get("acquisition", {})
    md = acq.get("metadata", {})
    from . import __version__
    return {"input": Path(s["input"]).name, "folder": str(Path(s["input"]).parent),
            "shape": im.get("shape"), "voxel_mm": im.get("voxel_sizes_mm"), "orientation": im.get("orientation"),
            "shells": [{"b": sh["b"], "count": sh["count"]} for sh in imp.get("gradients", {}).get("shells", [])],
            "pe": f"{acq.get('phase_encoding_voxel')} ({acq.get('phase_encoding_label')})",
            "readout_s": acq.get("total_readout_time_s"),
            "scanner": " ".join(str(x) for x in (md.get("Manufacturer", ""), md.get("ManufacturersModelName", ""),
                                                  f"{md.get('MagneticFieldStrength', '?')} T") if x),
            "version": __version__, "created": time.strftime("%Y-%m-%d %H:%M"),
            "total_minutes": s.get("total_minutes"), "device": s.get("compute_device"),
            "timings": [[k, round(float(v), 1)] for k, v in (s.get("timings_s") or {}).items()],
            "memory": s.get("peak_memory_gb") or {}, "memory_max": s.get("peak_memory_gb_max"),
            "system_memory": s.get("system_memory_gb"),
            "skipped": {k: s["steps"][k]["skipped"] for k in ("degibbs", "sdc") if "skipped" in s["steps"].get(k, {})}}


# ----------------------------------------------------------------------------- page
def write_html(path, ctx, pages) -> Path:
    path = Path(path)
    blocks = {}

    def safe(key, fn):
        try:
            blocks[key] = fn(ctx)
        except Exception as exc:  # one broken block must not lose the whole report
            blocks[key] = None
            blocks.setdefault("errors", []).append(f"{key}: {type(exc).__name__}: {exc}")
    ctx.setdefault("out_dir", path.parent)
    for key, fn in (("meta", _meta), ("advice", _advice), ("viewer", _viewer), ("motion", _motion),
                    ("residual", _residual), ("profiles", _profiles), ("connectomes", _connectomes),
                    ("tables", _tables)):
        safe(key, fn)
    ctx["_viewer_names"] = [v["name"] for v in (blocks.get("viewer") or {}).get("volumes", [])]
    safe("methods", _methods)
    safe("glossary", _glossary)
    figs = []
    for p in pages:
        if p["kind"] == "figure":
            figs.append({"title": p["title"], "section": _section_of(p["title"]),
                         "png": base64.b64encode(p["png"]).decode()})
    data = {**blocks, "checks": [{"status": s, "label": l, "value": v} for s, l, v in ctx["checks"]],
            "findings": ctx["findings"], "metrics": ctx["metrics"], "figures": figs,
            "history": ctx.get("history", []), "references": ctx.get("references", []),
            "sections": SECTIONS}
    blob = json.dumps(_jsonable(data), separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    tpl = (Path(__file__).parent / "report" / "template.html").read_text(encoding="utf-8")
    title = html.escape(f"dmriplat QA — {blocks.get('meta', {}).get('input', '') if blocks.get('meta') else ''}")
    path.write_text(tpl.replace("__TITLE__", title).replace("__DATA__", blob), encoding="utf-8")
    return path

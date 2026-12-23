"""Results on a template brain, drawn with yabplot (Anijärv 2026, MIT; optional extra ``viz3d``).

Four figures for a talk or a paper, from what the pipeline already computed or from a table made in
statistics software:

  cortex    one diffusion map or network measure in each cortical region
  tracts    one measure averaged along each TractSeg bundle
  network   the strongest connections of a connectome
  table     a column (t, effect size, …) of a CSV, by region or by tract

The brain, the regions and the bundles in the picture are templates: the figures show values, not
the anatomy of the person scanned. Nothing is tested here. Drawing runs in its own process
(``python -m dmriplat.brain_figures --render spec.json``): VTK needs the main thread on macOS, and a
crash of the graphics driver must not stop the app.

    dmri-brain --table stats.csv --value t -o t_values.png
    dmri-brain --workspace ~/dmriplat_workspace --kind tracts --metric FA -o fa.png
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from ._subproc import NO_WINDOW

PIP = ["yabplot>=0.7,<0.8", "pyvista>=0.46", "scikit-image>=0.20"]
TRACT_ATLAS = "bundleseg_tiny"          # TractSeg's bundle definitions, CC BY 4.0
VIEWS = {"left_lateral": "left side", "right_lateral": "right side", "left_medial": "left, inner side", "right_medial": "right, inner side",
         "superior": "from above", "anterior": "from the front (L on the right)"}
SCHAEFER = (100, 200, 300, 400, 1000)
MIN_COVERAGE = 0.5                      # regions less inside the diffusion brain mask are left out
NODAL = {"strength": "node strength", "degree": "node degree", "clustering": "clustering coefficient",
         "betweenness": "betweenness centrality", "participation": "participation coefficient"}
WEIGHTS = {"sift2": "SIFT2 weight", "count": "streamline count", "meanFA": "mean FA", "meanMD": "mean MD"}
CITE = ["Anijärv TE. yabplot: yet another brain plot for unified neuroimaging visualization in Python. "
        "J Open Source Softw 2026;11(128):11157. doi:10.21105/joss.11157"]
CITE_ATLAS = {
    "schaefer": "Schaefer A, et al. Local-global parcellation of the human cerebral cortex from intrinsic functional "
                "connectivity MRI. Cereb Cortex 2018;28:3095-3114. doi:10.1093/cercor/bhx179",
    "aparc": "Desikan RS, et al. An automated labeling system for subdividing the human cerebral cortex on MRI scans "
             "into gyral based regions of interest. NeuroImage 2006;31:968-980. doi:10.1016/j.neuroimage.2006.01.021",
    "tracts": "Rheault F. Population average atlas for RecobundlesX (BundleSeg) - TractSeg Definitions, version 1.0. "
              "Zenodo 2024. doi:10.5281/zenodo.12806268 (CC BY 4.0; streamlines subsampled)"}
HCP = ("The template surface was provided by the Human Connectome Project, WU-Minn Consortium (Principal Investigators: "
       "David Van Essen and Kamil Ugurbil; 1U54MH091657) funded by the 16 NIH Institutes and Centers that support the NIH "
       "Blueprint for Neuroscience Research; and by the McDonnell Center for Systems Neuroscience at Washington University.")


def installed() -> bool:
    import importlib.util
    importlib.invalidate_caches()
    return all(importlib.util.find_spec(m) is not None for m in ("yabplot", "pyvista", "skimage"))


# ----------------------------------------------------------------------------- names
def template_atlas(atlas: str) -> str | None:
    """dmriplat's atlas name → yabplot's, or None if that atlas cannot be drawn."""
    m = re.fullmatch(r"schaefer-(\d+)-7", atlas)
    if m and int(m[1]) in SCHAEFER:
        return f"schaefer{m[1]}"
    return "aparc" if atlas == "dk-t1" else None


def region_key(name: str) -> str:
    """A region name as the template spells it (ctx-lh-insula, lh_insula, insula-lh → L_insula)."""
    s = str(name).strip().strip('"')
    if s.startswith(("7Networks_", "17Networks_")):
        return s
    m = re.fullmatch(r"(?:ctx[-_.])?(lh|rh|l|r|left|right)[-_. ](.+)", s, re.I)
    if m:
        return f"{m[1][0].upper()}_{m[2]}"
    m = re.fullmatch(r"(.+)[-_. ](lh|rh)", s, re.I)
    return f"{m[2][0].upper()}_{m[1]}" if m else s


def tract_key(name: str) -> str:
    """AF_left from AF_left, "AF left", AF_L or measures.csv's bundle_tractseg_csd_AF_left_FA."""
    s = re.sub(r"[\s.\-]+", "_", str(name).strip().strip('"'))
    m = re.match(r"bundle_(?:tractseg_)?(?:csd|gqi|dti|tractseg)_(.+)$", s, re.I)
    if m:
        s = m[1]
        m = re.match(r"(.+?_(?:left|right)|CC(?:_[1-7])?|CA|MCP)(?:_.+)?$", s)
        s = m[1] if m else s
    return re.sub(r"_(L|R)$", lambda k: {"L": "_left", "R": "_right"}[k[1]], s)


def match(names, targets, key) -> dict:
    """{index of the row: target} for the names found among the targets (upper and lower case alike)."""
    low = {t.lower(): t for t in targets}
    out = {}
    for i, n in enumerate(names):
        t = low.get(key(n).lower())
        if t:
            out[i] = t
    return out


def targets(where: str) -> list:
    """Names the template can colour: where = "tracts" or a cortical atlas of yabplot."""
    from yabplot import get_atlas_regions
    if where == "tracts":
        return list(get_atlas_regions(TRACT_ATLAS, "tracts"))
    return [r for r in get_atlas_regions(where, "cortical") if "corpuscallosum" not in r]


# ----------------------------------------------------------------------------- values from the study
def _rows(ws, who: dict) -> tuple:
    """(scan rows, words for them): {"scan": id}, {"by": column, "value": v} or {"sample": …}."""
    from .tract_cohort import _rows as sample_rows
    if who.get("scan"):
        rows = [r for r in sample_rows(ws, "processed")[0] if r["scan"] == who["scan"]]
        if not rows:
            raise ValueError(f"{who['scan']} is not a processed scan (or it is excluded in the Study tab)")
        return rows, rows[0]["scan"]
    rows, _ = sample_rows(ws, who.get("sample") or "analysis")
    if who.get("by"):
        rows = [r for r in rows if str((r.get("metadata") or {}).get(who["by"], "")) == str(who.get("value"))]
        return rows, f"{who['by']} = {who.get('value')}"
    return rows, "analysis sample" if (who.get("sample") or "analysis") == "analysis" else "all processed scans"


def _tract_sources(out: Path) -> dict:
    from .export import _json
    d = {}
    for f in sorted((out / "TRACTOMETRY").glob("tractseg*/tractometry.json")) if (out / "TRACTOMETRY").is_dir() else []:
        d[f.parent.name] = _json(f).get("bundles") or {}
    return d


def options(ws, sample: str = "analysis") -> dict:
    """What can be drawn, from the scans of the study."""
    from .export import scan_maps, t1_route
    from .tract_cohort import _rows as sample_rows
    rows, cols = sample_rows(ws, sample)
    allrows, _ = sample_rows(ws, "processed")
    cortex, tracts, network = {}, {}, {}
    for r in allrows:
        out = Path(r["out"])
        maps = [m for m in scan_maps(out) if m != "mask"]
        cdir = out / "CONNECTOME"
        for d in sorted(cdir.glob("*/nodes.tsv")) if cdir.is_dir() else []:
            a = d.parent.name
            if not template_atlas(a):
                continue
            have = cortex.setdefault(a, [])
            if t1_route(out) is not None and (t1_route(out) / f"T1w_atlas-{a}_space-dwi.nii.gz").exists():
                have += [m for m in maps if m not in have]
            if (d.parent / "nodal_measures.tsv").exists():
                have += [f"node:{k}" for k in NODAL if f"node:{k}" not in have]
            w = network.setdefault(a, [])
            w += [k for k in WEIGHTS if (d.parent / f"connectome_{k}.txt").exists() and k not in w]
        for src, b in _tract_sources(out).items():
            have = tracts.setdefault(src, [])
            for s in b.values():
                have += [k[5:] for k in s if k.startswith("mean_") and k != "mean_length_mm" and k[5:] not in have]
    groups = {}
    for c in cols:
        n = Counter(str((r.get("metadata") or {}).get(c, "")) for r in rows)
        n.pop("", None)
        if 1 < len(n) <= 6 and min(n.values()) >= 2:      # groups, not a value for each person
            groups[c] = sorted(n)
    return {"installed": installed(), "scans": [r["scan"] for r in allrows], "n_sample": len(rows), "groups": groups,
            "cortex": {a: m for a, m in cortex.items() if m}, "tracts": tracts,
            "network": {a: w for a, w in network.items() if w}, "weights": WEIGHTS, "nodal": NODAL,
            "folder": str(Path(ws.root) / "figures" / "brain")}


def _average(per_scan: list, names) -> tuple:
    """Mean of each name over the scans that have it, and in how many it was found."""
    mean, n = {}, {}
    for k in names:
        v = [d[k] for d in per_scan if k in d and np.isfinite(d[k])]
        if v:
            mean[k], n[k] = float(np.mean(v)), len(v)
    return mean, n


def cortex_values(out_dir, atlas: str, metric: str, log=lambda m: None) -> dict:
    """{template region: value} of one scan."""
    from .export import _tsv, region_means, scan_maps
    out = Path(out_dir)
    if metric.startswith("node:"):
        rows = _tsv(out / "CONNECTOME" / atlas / "nodal_measures.tsv")
        return {region_key(r["name"]): float(r[metric[5:]]) for r in rows if r.get(metric[5:]) not in (None, "")}
    maps = scan_maps(out)
    if metric not in maps or "mask" not in maps:
        return {}
    return {region_key(r[2]): r[5] for r in region_means(out, {"mask": maps["mask"], metric: maps[metric]}, log, only=atlas)
            if r[5] is not None and r[9] >= MIN_COVERAGE}


def label_of(metric: str) -> str:
    if metric.startswith("node:"):
        return NODAL[metric[5:]]
    unit = " (mm²/s)" if metric in ("MD", "AD", "RD") or metric.endswith(("_MD", "_AD", "_RD")) else ""
    return metric.replace("_", " ") + unit


def study_spec(ws, req: dict, log=lambda m: None) -> dict:
    """The drawing (values, title, notes) for kind = cortex, tracts or network."""
    kind, notes = req.get("kind"), []
    rows, who = _rows(ws, req.get("who") or {})
    if not rows:
        raise ValueError("no scans to draw: accept scans in the Study tab, or choose one scan")
    if kind == "cortex":
        atlas, metric = req["atlas"], req["metric"]
        tpl = template_atlas(atlas)
        if tpl is None:
            raise ValueError(f"the atlas {atlas} has no template surface")
        per = [cortex_values(r["out"], atlas, metric, log) for r in rows]
        names, what = targets(tpl), f"{label_of(metric).split(' (')[0]} in {{n}} cortical regions"
        where, lab, how = tpl, label_of(metric), f"the mean of each region of the {atlas} atlas, read in the scan's own space"
    elif kind == "tracts":
        src, metric = req["source"], req["metric"]
        per = [{b: float(s[f"mean_{metric}"]) for b, s in _tract_sources(Path(r["out"])).get(src, {}).items()
                if s.get(f"mean_{metric}") is not None and "status" not in s} for r in rows]
        tpl, names = "tracts", targets("tracts")
        what, where, lab = f"mean {label_of(metric).split(' (')[0]} of {{n}} tracts", "tracts", label_of(metric)
        how = f"the mean along each bundle ({src})"
        if any(k in d for d in per for k in ("CA", "CC")):
            notes.append("CA (anterior commissure) and the whole CC are not in the template; CC_1 to CC_7 are.")
    elif kind == "network":
        return _network_spec(rows, who, req)
    else:
        raise ValueError(f"unknown figure: {kind}")
    used = [d for d in per if d]
    if not used:
        raise ValueError(f"no scan has {label_of(req['metric'])} for this figure")
    if len(used) < len(rows):
        notes.append(f"{len(rows) - len(used)} of {len(rows)} scans do not have this measure and are not in the average.")
    values, n = _average(used, names)
    if not values:
        raise ValueError("none of the names match the template")
    if min(n.values()) < len(used):
        few = [k for k in values if n[k] < len(used)]
        notes.append(f"{len(few)} average(s) are from fewer than {len(used)} scans: see the CSV.")
    src_txt = who if len(rows) == 1 and (req.get("who") or {}).get("scan") else f"mean of {len(used)} scan{'s' * (len(used) > 1)}, {who}"
    return {"kind": kind, "where": where, "values": values, "n": n, "label": lab, "missing": [k for k in names if k not in values],
            "title": what[0].upper() + what[1:].format(n=len(values)) + f" — {src_txt}", "scans": len(used),
            "how": how, "notes": notes, "signed": min(values.values()) < 0}


def _network_spec(rows, who, req) -> dict:
    from .export import _tsv
    atlas, w = req["atlas"], req.get("weight") or "sift2"
    tpl = template_atlas(atlas)
    if tpl is None or w not in WEIGHTS:
        raise ValueError(f"the network {atlas} / {w} cannot be drawn")
    names = targets(tpl)
    mats, notes = [], []
    for r in rows:
        d = Path(r["out"]) / "CONNECTOME" / atlas
        if not (d / f"connectome_{w}.txt").exists():
            continue
        have = [region_key(x["name"]) for x in _tsv(d / "nodes.tsv")]
        A = np.loadtxt(d / f"connectome_{w}.txt")
        ix = {k: i for i, k in enumerate(have)}
        M = np.zeros((len(names), len(names)))
        ok = [j for j, k in enumerate(names) if k in ix]
        M[np.ix_(ok, ok)] = A[np.ix_([ix[names[j]] for j in ok], [ix[names[j]] for j in ok])]
        mats.append(M)
    if not mats:
        raise ValueError("no scan has this connectome")
    if len(mats) < len(rows):
        notes.append(f"{len(rows) - len(mats)} of {len(rows)} scans do not have this connectome and are not in the average.")
    M = np.mean(mats, axis=0)
    np.fill_diagonal(M, 0)
    if not (M > 0).any():
        raise ValueError("the connectome is empty")
    top = min(max(float(req.get("top") or 5), 0.5), 100)
    pos = np.sort(M[np.triu_indices(len(M), 1)])[::-1]
    pos = pos[pos > 0]
    keep = max(1, int(round(len(pos) * top / 100)))
    cut = pos[keep - 1]
    log10 = w in ("sift2", "count")
    D = np.where(M >= cut, np.log10(M + 1) if log10 else M, 0.0)
    notes.append("Subcortical and cerebellar regions of the connectome are not drawn.")
    return {"kind": "network", "where": tpl, "matrix": D.tolist(), "names": names, "notes": notes, "scans": len(mats),
            "label": ("log₁₀(" + WEIGHTS[w] + " + 1)") if log10 else WEIGHTS[w], "signed": False,
            "title": f"Strongest {top:g} % of the cortical connections ({WEIGHTS[w]}) — "
                     + (who if (req.get("who") or {}).get("scan") else f"mean of {len(mats)} scan{'s' * (len(mats) > 1)}, {who}"),
            "edges": [[names[i], names[j], float(M[i, j])] for i, j in np.argwhere(np.triu(M, 1) >= cut)],
            "how": f"{WEIGHTS[w]} between the regions of the {atlas} atlas; the {keep} strongest of {len(pos)} connections are drawn"}


# ----------------------------------------------------------------------------- values from a statistics table
VALUE_COLS = ["t", "tvalue", "tstat", "statistic", "stat", "z", "zvalue", "cohensd", "d", "effectsize", "effect", "estimate", "beta",
              "b", "coef", "difference", "diff", "r", "f", "value", "mean"]
P_COLS = ["pfdr", "padj", "padjusted", "pcorrected", "q", "qvalue", "p", "pvalue", "pr(>|t|)", "sig", "significance"]


def _num(v):
    s = str(v).strip().replace("−", "-").lstrip("<").strip()
    if re.fullmatch(r"[-+]?\d*,\d+(e[-+]?\d+)?", s, re.I):       # decimal comma
        s = s.replace(",", ".")
    try:
        x = float(s)
        return x if np.isfinite(x) else None
    except ValueError:
        return None


def _col(cols, wanted):
    low = {re.sub(r"[\s_.\-']+", "", c).lower(): c for c in cols}
    return next((low[w] for w in wanted if w in low), None)


def read_stats(text: str) -> dict:
    """Finds the name column, what the names are (tracts or an atlas) and the numeric columns of a table."""
    from .cohort import read_table
    cols, rows = read_table(text)
    if not cols or not rows:
        raise ValueError("the table is empty")
    best = None
    # only the atlases that the names can come from: each one is a download the first time
    words = {str(v) for x in rows for v in x.values()}
    sch = sum(w.startswith("7Networks_") for w in words)
    sizes = [n for n in SCHAEFER if n >= sch] or [SCHAEFER[-1]]
    for where in [f"schaefer{n}" for n in sizes] if sch else ["tracts", "aparc"]:
        try:
            tg = targets(where)
        except Exception:                         # an atlas that is not downloaded and cannot be now
            continue
        for c in cols:
            m = match([r[c] for r in rows], tg, tract_key if where == "tracts" else region_key)
            # the same names are in several Schaefer atlases: the one with most of its regions in the table
            score = (len(m), len(set(m.values())) / len(tg))
            if m and (best is None or score > best[0]):
                best = (score, c, where, m)
        if sch and best and len(best[3]) == sch:       # the smallest atlas that has every name
            break
    if best is None:
        raise ValueError("no column has names of tracts (AF_left) or of cortical regions (7Networks_LH_Vis_1, lh_insula) that can be drawn")
    _, name, where, m = best
    numeric = [c for c in cols if c != name and sum(_num(r[c]) is not None for r in rows) >= max(1, len(rows) // 2)]
    if not numeric:
        raise ValueError("no column with numbers")
    p = _col(numeric, P_COLS)
    value = _col(numeric, VALUE_COLS) or next((c for c in numeric if c != p), numeric[0])
    return {"name": name, "where": where, "numeric": numeric, "value": value, "p": p, "rows": len(rows), "matched": len(m),
            "unmatched": [rows[i][name] for i in range(len(rows)) if i not in m][:40], "_rows": rows, "_match": m}


def table_spec(text: str, req: dict) -> dict:
    s = read_stats(text)
    value, p, alpha = req.get("value") or s["value"], req.get("p") or None, req.get("alpha")
    for c in (value, p):
        if c and c not in s["numeric"]:
            raise ValueError(f"no numbers in the column {c}")
    vals, dup, hidden = {}, set(), []
    for i, t in s["_match"].items():
        r = s["_rows"][i]
        v = _num(r[value])
        if v is None:
            continue
        if t in vals or t in hidden:
            dup.add(t)
        if p and alpha:
            pv = _num(r[p])
            if pv is None or pv >= float(alpha):
                hidden.append(t)
                continue
        vals[t] = v
    if dup:
        raise ValueError(f"{len(dup)} name(s) are in the table more than once (e.g. {sorted(dup)[0]}): keep one row for each "
                         "tract or region, for example only the row of the group effect")
    if not vals:
        raise ValueError(f"nothing to draw: no value with {p} < {alpha}" if hidden else "nothing to draw")
    names, notes = targets(s["where"]), []
    if hidden:
        notes.append(f"Grey: {p} ≥ {float(alpha):g} ({len(hidden)}) or not in the table.")
    if s["unmatched"]:
        notes.append(f"{s['rows'] - s['matched']} row(s) could not be drawn: {', '.join(s['unmatched'][:6])}"
                     + ("…" if len(s["unmatched"]) > 6 else ""))
    unit = "tracts" if s["where"] == "tracts" else "cortical regions"
    return {"kind": "table", "where": s["where"], "values": vals, "n": {}, "label": req.get("label") or value,
            "missing": [k for k in names if k not in vals], "title": req.get("title") or
            (f"{value}: {len(vals)} {unit}" + (f" with {p} < {float(alpha):g}" if p and alpha else "")),
            "how": f"the column “{value}” of a table made outside dmriplat", "notes": notes, "scans": None,
            "signed": min(vals.values()) < 0}


# ----------------------------------------------------------------------------- drawing
def tract_tubes(folder: Path, radius: float = 0.32) -> Path:
    """The template bundles as surfaces (<tract>.vtk), drawn like regions instead of as thick lines.

    VTK draws thick lines and "lines as tubes" with a geometry shader, which macOS emulates: on Apple
    computers tubes are missing or take many minutes. Surfaces draw everywhere."""
    import nibabel as nib
    import pyvista as pv
    from yabplot.data import _find_tract_files, _resolve_resource_path      # yabplot is pinned below 0.8
    for name, f in _find_tract_files(_resolve_resource_path(TRACT_ATLAS, "tracts")).items():
        sl = [np.asarray(x, np.float32) for x in nib.streamlines.load(str(f)).streamlines if len(x) > 1]
        n = np.array([len(x) for x in sl])
        first = np.concatenate([[0], np.cumsum(n)[:-1]])
        cells = np.concatenate([np.r_[k, np.arange(a, a + k)] for a, k in zip(first, n)])
        tube = pv.PolyData(np.concatenate(sl), lines=cells).tube(radius=radius, n_sides=5)
        tube.clear_data()
        tube.save(str(folder / f"{name}.vtk"))
    return folder


GL_HELP = {
    "linux": "On Ubuntu or Debian:  sudo apt install libegl1 libgl1-mesa-dri  — then draw again.",
    "win32": "Install or update the graphics driver of this computer. On a remote desktop or a virtual machine without a "
             "graphics card, use a computer that has one."}


def explain(stderr: str, code: int) -> str:
    """The reason a drawing failed, in words a user can act on."""
    text = re.sub(r"\x1b\[[0-9;]*m", "", stderr or "")
    if re.search(r"osmesa|bad X server|failed to (?:get|create).*(?:context|EGL)|OpenGL", text, re.I) and "Traceback" not in text:
        return ("this computer has no graphics (OpenGL) driver that the 3D library can use. "
                + GL_HELP.get("linux" if sys.platform.startswith("linux") else sys.platform, "Update the system.")
                + " Everything else in dmriplat works without it.")
    last = [x for x in text.strip().splitlines() if x.strip()]
    return last[-1] if last else f"the graphics process stopped ({code})"


def limits(values, signed: bool, lo=None, hi=None) -> list:
    v = np.asarray(list(values), float)
    if signed:
        m = max(abs(x) for x in (lo, hi) if x is not None) if (lo is not None or hi is not None) else float(np.abs(v).max())
        return [-(m or 1.0), m or 1.0]
    a, b = float(v.min()) if lo is None else lo, float(v.max()) if hi is None else hi
    if b <= a:
        if lo is not None and hi is not None:
            raise ValueError("the smallest colour value must be below the largest")
        pad = abs(a) * 0.05 or 0.5
        a, b = a - pad, b + pad
    return [a, b]


def draw(spec: dict, png) -> Path:
    """Draws a specification (in its own process: see ``render``)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pyvista as pv
    import yabplot as yab
    pv.OFF_SCREEN = True
    net, tracts = spec["kind"] == "network", spec["where"] == "tracts"
    cmap = "RdBu_r" if spec.get("signed") else "viridis"
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 11})
    views = (["left_lateral", "superior", "anterior"] if net else ["left_lateral", "superior", "anterior", "right_lateral"] if tracts
             else ["left_lateral", "left_medial", "superior", "right_medial", "right_lateral"])
    # one square panel per view, as large as the page width allows; colour bars to the right
    wide, bars = 9.0, 1.7 if net else 0.95
    side = (wide - bars) / len(views)
    tall = side * (0.8 if spec["where"] != "tracts" and not net else 1.0)
    fig = plt.figure(figsize=(wide, tall + 0.75))
    ax = fig.add_axes([0.0, 0.42 / (tall + 0.75), 1 - (0 if net else 0.02), tall / (tall + 0.75)])
    kw = dict(ax=ax, views=views, layout=(1, len(views)), figsize=(side * len(views), tall), zoom=1.35 if tracts or net else 1.3)
    if net:
        M = np.array(spec["matrix"])
        yab.plot_connectome(matrix=M, atlas=spec["where"], edge_threshold=0, edge_cmap=cmap,
                            edge_vminmax=limits(M[M > 0], False, spec.get("lo"), spec.get("hi")), **kw)
    else:
        rng = limits(spec["values"].values(), spec.get("signed"), spec.get("lo"), spec.get("hi"))
        if tracts:
            with tempfile.TemporaryDirectory() as td:
                yab.plot_subcortical(data=spec["values"], custom_atlas_path=str(tract_tubes(Path(td))), cmap=cmap, vminmax=rng,
                                     nan_color="#D0D0D0", nan_alpha=0.12, bmesh_alpha=0.08, cbar_kwargs=dict(label=spec["label"]), **kw)
        else:
            yab.plot_cortical(data=spec["values"], atlas=spec["where"], cmap=cmap, vminmax=rng, nan_color=(0.85, 0.85, 0.85),
                              cbar_kwargs=dict(label=spec["label"]), **kw)
    fig.canvas.draw()
    box = ax.get_window_extent().transformed(fig.transFigure.inverted())
    for i, v in enumerate(views):
        fig.text(box.x0 + box.width * (i + 0.5) / len(views), box.y0 - 0.01, VIEWS[v], ha="center", va="top", fontsize=8)
    fig.text(0.01, max(box.y1, 0.0) + 0.03, spec["title"], fontsize=11, va="bottom", wrap=True)
    foot = "Template brain, not the anatomy of the person scanned."
    if not net:
        foot += " Grey: no value." if not any(n.startswith("Grey") for n in spec["notes"]) else ""
        foot += "".join(" " + n for n in spec["notes"] if n.startswith("Grey"))
    else:
        foot += f" Edge colour: {spec['label']}. Node size and shade: summed weight of the connections drawn."
    fig.text(0.01, box.y0 - 0.2 / fig.get_figheight() - 0.02, foot, fontsize=8, color="#555555", va="top")
    fig.savefig(png, dpi=250, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return Path(png)


def methods_text(spec: dict) -> str:
    """What the figure shows and how to cite it, for a caption or a Methods section."""
    from . import __version__
    a = "tracts" if spec["where"] == "tracts" else "aparc" if spec["where"] == "aparc" else "schaefer"
    avg = f", averaged over {spec['scans']} scans" if (spec.get("scans") or 0) > 1 else ""
    t = [spec["title"] + ".",
         f"Colours show {spec['how']}{avg}. The figure was drawn with yabplot from dmriplat {__version__}, on a template brain "
         "and template " + ("bundles" if a == "tracts" else "regions") + ": it shows values, not individual anatomy."]
    t += spec["notes"]
    return "\n".join(t) + "\n\nReferences\n" + "\n".join([*CITE, CITE_ATLAS[a]]) + "\n\nAcknowledgement\n" + HCP + "\n"


def _write_csv(spec: dict, path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if spec["kind"] == "network":
            w.writerow(["region_1", "region_2", "weight"])
            w.writerows([a, b, f"{v:.6g}"] for a, b, v in spec["edges"])
        else:
            w.writerow(["name", "value", "scans"])
            w.writerows([k, f"{v:.6g}", spec["n"].get(k, "")] for k, v in spec["values"].items())


def render(spec: dict, png, timeout: int = 600) -> dict:
    """Draws in a separate process; writes the values (CSV) and the text beside the picture."""
    if not installed():
        raise RuntimeError("yabplot is not installed: Models tab, or  dmri-models install brainfigures")
    png = Path(png)
    png.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        sj, tmp = Path(td) / "spec.json", Path(td) / "figure.png"
        sj.write_text(json.dumps({k: v for k, v in spec.items() if k != "edges"}), encoding="utf-8")
        try:
            r = subprocess.run([sys.executable, "-m", "dmriplat.brain_figures", "--render", str(sj), "-o", str(tmp)],
                               capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout, **NO_WINDOW)
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"the figure was not finished after {timeout // 60} minutes; this computer's graphics may be too "
                               "slow. Please report it with your system and dmriplat version") from None
        if r.returncode or not tmp.exists():
            raise RuntimeError("the figure could not be drawn: " + explain(r.stderr or r.stdout, r.returncode))
        png.write_bytes(tmp.read_bytes())
    _write_csv(spec, png.with_suffix(".csv"))
    text = methods_text(spec)
    png.with_suffix(".txt").write_text(text, encoding="utf-8")
    return {"png": str(png), "csv": str(png.with_suffix(".csv")), "txt": str(png.with_suffix(".txt")), "text": text,
            "title": spec["title"], "notes": spec["notes"]}


def figure(ws, req: dict) -> dict:
    """One figure as asked in the app, saved in <workspace>/figures/brain."""
    spec = table_spec(req.get("table") or "", req) if req.get("kind") == "table" else study_spec(ws, req)
    for k in ("lo", "hi"):
        spec[k] = _num(req[k]) if req.get(k) not in (None, "") else None
    who = req.get("who") or {}
    bits = [req["kind"], req.get("atlas") or req.get("source"), req.get("metric") or req.get("weight") or req.get("value"),
            who.get("scan") or (f"{who['by']}-{who.get('value')}" if who.get("by") else None if req["kind"] == "table" else "sample")]
    if req["kind"] == "table":
        bits.insert(1, Path(req.get("file") or "table").stem)
    name = "_".join(re.sub(r"[^A-Za-z0-9.\-]+", "-", str(b)).strip("-") for b in bits if b)[:120]
    return render(spec, Path(ws.root) / "figures" / "brain" / f"{name}.png")


def install(log=print) -> Path:
    """yabplot from PyPI, then the templates of the default figures (so that they work offline)."""
    subprocess.run([sys.executable, "-m", "pip", "install", *PIP], check=True, **NO_WINDOW)
    code = ("from yabplot import get_atlas_regions as g; from yabplot.data import get_surface_paths as s; "
            "s('midthickness','bmesh'); "
            f"[g(a,'cortical') for a in ('schaefer100','schaefer400','aparc')]; g('{TRACT_ATLAS}','tracts')")
    if subprocess.run([sys.executable, "-c", code], **NO_WINDOW).returncode:
        log("yabplot is installed, but its brain templates could not be downloaded now; it tries again at the first figure")
    return Path(sys.prefix)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="dmri-brain", description="Results on a template brain (yabplot).")
    p.add_argument("--render", help=argparse.SUPPRESS)
    p.add_argument("--table", help="CSV or TSV with one row per tract or cortical region")
    p.add_argument("--value", help="--table: column to draw (default: t, z, estimate… if there is one)")
    p.add_argument("--p", help="--table: column of p values")
    p.add_argument("--alpha", type=float, help="--table: draw only p below this")
    p.add_argument("--workspace")
    p.add_argument("--kind", choices=["cortex", "tracts", "network"])
    p.add_argument("--scan", help="one scan (default: the average of the analysis sample)")
    p.add_argument("--atlas", default="schaefer-100-7")
    p.add_argument("--source", default="tractseg_csd")
    p.add_argument("--metric", default="FA")
    p.add_argument("--weight", default="sift2", choices=list(WEIGHTS))
    p.add_argument("--top", type=float, default=5, help="network: strongest connections drawn, in %%")
    p.add_argument("--min", type=float, dest="lo")
    p.add_argument("--max", type=float, dest="hi")
    p.add_argument("-o", "--out", required=True)
    a = p.parse_args(argv)
    if a.render:
        draw(json.loads(Path(a.render).read_text(encoding="utf-8")), a.out)
        return 0
    try:
        if a.table:
            spec = table_spec(Path(a.table).read_text(encoding="utf-8-sig"), {"value": a.value, "p": a.p, "alpha": a.alpha})
        elif a.workspace and a.kind:
            from .gui.server import Workspace
            spec = study_spec(Workspace(a.workspace), {"kind": a.kind, "atlas": a.atlas, "source": a.source, "metric": a.metric,
                                                       "weight": a.weight, "top": a.top, "who": {"scan": a.scan} if a.scan else {}})
        else:
            p.error("give --table, or --workspace and --kind")
        spec["lo"], spec["hi"] = a.lo, a.hi
        r = render(spec, a.out)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"wrote {r['png']}, with the values (.csv) and the text for a caption (.txt)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

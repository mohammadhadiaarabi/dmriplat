"""Tract profiles across a study: every scan's profile along a bundle, group averages with 95 %
confidence bands, left–right comparison and asymmetry, and the bundle's mean course in 3D.

Descriptive only: no statistical tests (those are done in the user's statistics software, from
``dmri-export``'s ``tract_profiles.csv``). The confidence band of a group is the 95 % confidence
interval of its mean at each node (t distribution, n − 1 degrees of freedom); nodes flagged as
unreliable in a scan (``ok`` = 0: fewer than 10 streamlines, or no value) are left out of that
scan's curve unless asked otherwise.

Node k is the same anatomical position in every scan: profiles run along the bundle's dominant
MNI axis (left → right, posterior → anterior or inferior → superior; dmriplat.tractometry).

    dmri-tractometry cohort ~/dmriplat_workspace --bundle AF_left --metric FA --by group -o af_fa.png
    dmri-tractometry cohort ~/dmriplat_workspace --bundle CST_left --metric MD --view lr -o cst.svg --csv cst.csv
"""

from __future__ import annotations

import re

import json
import math
from pathlib import Path

import numpy as np
from scipy import stats as sps

N_NODES = 100
AXES = (("left", "right"), ("posterior", "anterior"), ("inferior", "superior"))
_CACHE: dict = {}
MISSING = ("", "n/a", "NA", "nan", "None")


# ----------------------------------------------------------------------------- reading
def read_profiles_ok(path) -> dict:
    """profiles.tsv → {(bundle, metric): (values (n,), ok (n,) bool)}; cached by file and mtime."""
    p = Path(path)
    key = (str(p), p.stat().st_mtime)
    if key in _CACHE:
        return _CACHE[key]
    d = {}
    lines = p.read_text(encoding="utf-8").splitlines()
    cols = lines[0].split("\t") if lines else []
    has_ok = "ok" in cols
    for ln in lines[1:]:
        f = ln.split("\t")
        if len(f) < 4:
            continue
        b, j, m, v = f[0], int(f[1]), f[2], f[3]
        val = float(v) if v not in MISSING else np.nan
        if has_ok and len(f) > 5:
            ok = f[5] == "1"
        else:                                    # files from 0.15.0 have no ok column
            ok = math.isfinite(val) and (len(f) < 5 or int(f[4] or 0) >= 10)
        d.setdefault((b, m), {})[j] = (val, ok)
    out = {}
    for k, v in d.items():
        n = max(v) + 1
        vals, oks = np.full(n, np.nan), np.zeros(n, bool)
        for j, (a, o) in v.items():
            vals[j], oks[j] = a, o
        out[k] = (vals, oks & np.isfinite(vals))
    if len(_CACHE) > 400:
        _CACHE.clear()
    _CACHE[key] = out
    return out


def _sources(out: Path) -> dict:
    """{source name: folder} of a scan's tract profiles (TRACTOMETRY/<run>, MARKOV/<run>)."""
    s = {}
    for d in sorted(out.glob("TRACTOMETRY/*")):
        if (d / "profiles.tsv").exists():
            s[d.name] = d
    for d in sorted(out.glob("MARKOV/*")):
        if (d / "profiles.tsv").exists():
            s["markov_" + d.name] = d
    if (out / "CEREBELLUM" / "cerebellar_profiles.tsv").exists():
        s["cerebellum"] = out / "CEREBELLUM"
    return s


def _profile_file(folder: Path) -> Path:
    return folder / ("cerebellar_profiles.tsv" if folder.name == "CEREBELLUM" else "profiles.tsv")


def _rows(ws, sample: str):
    from .export import sample_rows
    rows, meta = sample_rows(ws, sample)
    for r in rows:
        r["out"] = Path(ws.out_dir(r["scan"]))
    return rows, meta


def options(ws, sample: str = "analysis") -> dict:
    """Sources, bundles and metrics available in the sample, and the participant columns."""
    rows, meta = _rows(ws, sample)
    src = {}
    for r in rows:
        for name, folder in _sources(r["out"]).items():
            s = src.setdefault(name, {"scans": 0, "bundles": set(), "metrics": set()})
            s["scans"] += 1
            try:
                P = read_profiles_ok(_profile_file(folder))
            except (OSError, ValueError):
                continue
            for b, m in P:
                s["bundles"].add(b)
                s["metrics"].add(m)
    order = ("FA", "MD", "AD", "RD")
    cols = {}
    for c in meta:
        vals = [str((r.get("metadata") or {}).get(c, "")).strip() for r in rows]
        vals = [v for v in vals if v not in MISSING]
        numeric = bool(vals) and all(_num(v) is not None for v in vals)
        lv = sorted(set(vals))
        cols[c] = {"numeric": numeric and len(lv) > 6, "levels": [] if numeric and len(lv) > 6 else lv, "n": len(vals)}
    return {"sample": sample, "scans": len(rows), "columns": cols,
            "sources": {k: {"scans": v["scans"], "bundles": sorted(v["bundles"]),
                            "metrics": sorted(v["metrics"], key=lambda m: (order.index(m) if m in order else 9, m))}
                        for k, v in src.items()}}


def _num(v):
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def partner(bundle: str) -> str | None:
    """The other side's bundle (AF_left ↔ AF_right, CPH_L ↔ CPH_R), or None."""
    for a, b in (("_left", "_right"), ("_right", "_left"), ("_L", "_R"), ("_R", "_L")):
        if bundle.endswith(a):
            return bundle[: -len(a)] + b
    m = re.search(r"(?<=[a-z])([LR])(?=$|_)", bundle)      # AutoTrack: ArcuateFasciculusL, CingulumL_FrontalParietal
    if m:
        return bundle[:m.start()] + {"L": "R", "R": "L"}[m.group(1)] + bundle[m.end():]
    return None


# ----------------------------------------------------------------------------- geometry
def scan_core(folder: Path, bundle: str):
    """The bundle's core (n, 3) in MNI mm (subject world if no transform was stored), or None."""
    f = folder / "cores.json"
    if not f.exists():
        return None
    try:
        d = json.loads(f.read_text(encoding="utf-8"))
    except ValueError:
        return None
    c = (d.get("cores_world_mm") or {}).get(bundle)
    if not c:
        return None
    c = np.asarray(c, float)
    T = d.get("to_mni")
    if T is not None:
        T = np.asarray(T, float)
        c = c @ T[:3, :3].T + T[:3, 3]
    return c


def mean_core(folders: list, bundle: str):
    """Mean core over scans (node by node), or None."""
    cs = [c for c in (scan_core(f, bundle) for f in folders) if c is not None]
    if not cs:
        return None
    n = min(len(c) for c in cs)
    return np.mean([c[:n] for c in cs], 0)


def orient_scans(cores: list) -> tuple:
    """Which scans' profiles run the other way round from the rest.

    Each scan's profile direction is fixed by its bundle's dominant MNI axis; for a bundle that
    runs obliquely (between two axes) that choice can differ between scans, and node k would then
    be at opposite ends. Each core is compared, forwards and reversed, with the mean of the
    others (twice: the mean is re-estimated after the first pass). Returns (reversed flags,
    mean core of the oriented cores); cores may be None (not stored)."""
    idx = [i for i, c in enumerate(cores) if c is not None]
    rev = [False] * len(cores)
    if len(idx) < 2:
        return rev, (cores[idx[0]] if idx else None)
    n = min(len(cores[i]) for i in idx)
    C = {i: np.asarray(cores[i][:n], float) for i in idx}
    ref = C[idx[0]]
    for _ in range(2):
        for i in idx:
            c = C[i]
            rev[i] = np.linalg.norm(c[::-1] - ref, axis=1).mean() < np.linalg.norm(c - ref, axis=1).mean()
        ref = np.mean([C[i][::-1] if rev[i] else C[i] for i in idx], 0)
    return rev, ref


def direction(core) -> dict:
    """Which way node 0 → last runs: {"axis", "start", "end"} (names of the anatomical directions)."""
    if core is None or len(core) < 2:
        return {"axis": None, "start": "start", "end": "end"}
    e = core[-1] - core[0]
    xs = core[:, 0]
    if xs.min() < -10 and xs.max() > 10 and core[0, 0] * core[-1, 0] < 0:
        ax = 0
    else:
        ax = int(np.argmax(np.abs(e)))
    a, b = AXES[ax]
    return {"axis": ax, "start": a if e[ax] >= 0 else b, "end": b if e[ax] >= 0 else a}


def lr_flip(core_l, core_r) -> bool:
    """Whether the right bundle's nodes must be reversed to match the left's mirror image
    (bundles running left → right go medial → lateral on one side, lateral → medial on the other)."""
    if core_l is None or core_r is None:
        return False
    m = core_r * np.array([-1, 1, 1])
    n = min(len(core_l), len(m))
    return float(np.linalg.norm(core_l[:n] - m[::-1][:n], axis=1).mean()) < \
        float(np.linalg.norm(core_l[:n] - m[:n], axis=1).mean())


# ----------------------------------------------------------------------------- summaries
def band(values: np.ndarray, level: float = 0.95) -> dict:
    """Per node: mean, SD, n and the confidence interval of the mean (t, n − 1 df); NaN ignored.
    No interval below 3 scans: from two values it is wider than the measure's whole range."""
    V = np.asarray(values, float)
    n = np.isfinite(V).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(n > 0, np.nansum(V, 0) / np.maximum(n, 1), np.nan)
        dev = np.where(np.isfinite(V), V - mean, 0)
        sd = np.where(n > 1, np.sqrt((dev ** 2).sum(0) / np.maximum(n - 1, 1)), np.nan)
        t = np.where(n > 2, sps.t.ppf(0.5 + level / 2, np.maximum(n - 1, 1)), np.nan)
        half = t * sd / np.sqrt(np.maximum(n, 1))
    return {"mean": mean, "sd": sd, "n": n, "lo": mean - half, "hi": mean + half}


def asymmetry(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """(L − R) / ((L + R) / 2) per node: positive = higher on the left."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return (left - right) / ((left + right) / 2)


def _clean(a):
    return [None if not np.isfinite(x) else round(float(x), 7) for x in np.asarray(a, float)]


def profiles(ws, source: str, bundle: str, metric: str, sample: str = "analysis", by: str = "",
             view: str = "bundle", reliable_only: bool = True, context: bool = True) -> dict:
    """Curves, group summaries and geometry for one bundle × metric.

    ``view``: "bundle" (the bundle), "lr" (left and right side by side: two panels), "asym"
    (asymmetry index per scan). ``by``: a participant column to group (categorical) or colour
    (numeric) the scans by."""
    rows, meta = _rows(ws, sample)
    if by and by not in meta:
        raise ValueError(f"no participant column {by!r}")
    other = partner(bundle)
    if view in ("lr", "asym") and other is None:
        raise ValueError(f"{bundle} has no left/right partner")
    names = [bundle] + ([other] if view in ("lr", "asym") else [])
    folders, curves = [], []
    for r in rows:
        f = _sources(r["out"]).get(source)
        if f is None:
            continue
        try:
            P = read_profiles_ok(_profile_file(f))
        except (OSError, ValueError):
            continue
        got = {}
        for b in names:
            if (b, metric) in P:
                v, ok = P[(b, metric)]
                got[b] = (np.where(ok, v, np.nan) if reliable_only else v, ok)
        if bundle not in got:
            continue
        folders.append(f)
        g = str((r.get("metadata") or {}).get(by, "")).strip() if by else ""
        curves.append({"scan": r["scan"], "participant": r["participant"], "session": r["session"],
                       "group": g if g not in MISSING else "", "values": got})
    if view in ("lr", "asym") and curves and not any(other in c["values"] for c in curves):
        raise ValueError(f"no scan has {other}: {bundle} has no left/right partner here")
    cores, n_rev = {}, {}
    for b in names:                              # scans whose profile runs the other way: turned round
        rev, cores[b] = orient_scans([scan_core(f, b) for f in folders])
        n_rev[b] = int(sum(rev))
        for c, r_ in zip(curves, rev):
            if r_ and b in c["values"]:
                v, ok = c["values"][b]
                c["values"][b] = (v[::-1], ok[::-1])
    flip = view in ("lr", "asym") and lr_flip(cores[bundle], cores.get(other))
    if flip:                                     # match the partner's nodes to the bundle's
        for c in curves:
            if other in c["values"]:
                v, ok = c["values"][other]
                c["values"][other] = (v[::-1], ok[::-1])
        cores[other] = cores[other][::-1] if cores[other] is not None else None
    numeric = False
    if by:
        vals = [c["group"] for c in curves if c["group"]]
        numeric = bool(vals) and all(_num(v) is not None for v in vals) and len(set(vals)) > 6
    panels = names if view == "lr" else [bundle]
    out_panels = []
    for b in panels:
        series = []
        for c in curves:
            if view == "asym":
                if other not in c["values"]:
                    continue
                y = asymmetry(c["values"][bundle][0], c["values"][other][0])
            elif b in c["values"]:
                y = c["values"][b][0]
            else:
                continue
            series.append((c, y))
        if numeric or not by:
            groups = {"all scans": [y for _, y in series]}
        else:
            groups = {}
            for c, y in series:
                groups.setdefault(c["group"] or "(no value)", []).append(y)
            groups = dict(sorted(groups.items(), key=lambda kv: (kv[0] == "(no value)", kv[0])))
        out_panels.append({
            "bundle": b, "title": (f"{bundle} vs {other}: asymmetry (L − R) / mean" if view == "asym" else b),
            "curves": [{"scan": c["scan"], "participant": c["participant"], "session": c["session"], "group": c["group"],
                        "values": _clean(y)} for c, y in series],
            "groups": [{"name": k, "n_scans": len(v), **{kk: _clean(vv) if kk != "n" else [int(x) for x in vv]
                                                       for kk, vv in band(np.array(v)).items()}}
                       for k, v in groups.items() if len(v)]})
    geo = {"cores": {b: (None if c is None else np.round(c, 2).tolist()) for b, c in cores.items()},
           "direction": direction(cores[bundle]), "partner": other, "partner_reversed": bool(flip),
           "scans_reversed": n_rev}
    if context and folders:
        ctx = {}
        try:
            d = json.loads((folders[0] / "cores.json").read_text(encoding="utf-8"))
            for b in (d.get("cores_world_mm") or {}):
                c = scan_core(folders[0], b)
                if c is not None and b not in names:
                    ctx[b] = np.round(c[:: max(1, len(c) // 20)], 1).tolist()
        except (OSError, ValueError):
            pass
        geo["context"] = ctx
    return {"source": source, "bundle": bundle, "metric": metric, "view": view, "by": by, "numeric_by": numeric,
            "reliable_only": reliable_only, "sample": sample, "scans": len(curves), "panels": out_panels, "geometry": geo}


def summary_csv(res: dict) -> str:
    """The plotted group summaries as CSV (one row per panel × group × node)."""
    lines = ["panel,group,node,mean,ci95_low,ci95_high,sd,n"]
    for p in res["panels"]:
        for g in p["groups"]:
            for j in range(len(g["mean"])):
                v = [g[k][j] for k in ("mean", "lo", "hi", "sd")]
                lines.append(",".join([p["bundle"], '"' + g["name"].replace('"', "'") + '"', str(j)]
                                      + ["" if x is None else f"{x:.6g}" for x in v] + [str(g["n"][j])]))
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------- figure (CLI)
PALETTE = ("#2a7ab9", "#d1495b", "#3c9d5d", "#e0a526", "#7b5ea7", "#5aa9b3", "#a0522d", "#777777")


def figure(res: dict, path, individual: bool = True, dpi: int = 200) -> Path:
    """The same plot as the Tracts tab, with matplotlib (PNG, SVG or PDF by the file name)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = res["panels"]
    fig, axs = plt.subplots(1, len(panels), figsize=(5.6 * len(panels), 3.8), squeeze=False, sharey=True)
    d = res["geometry"]["direction"]
    for ax, p in zip(axs[0], panels):
        x = np.arange(len(p["groups"][0]["mean"])) if p["groups"] else np.arange(N_NODES)
        colours = {g["name"]: PALETTE[i % len(PALETTE)] for i, g in enumerate(p["groups"])}
        if individual:
            num = res["numeric_by"]
            vals = [_num(c["group"]) for c in p["curves"]] if num else []
            lo, hi = (min(v for v in vals if v is not None), max(v for v in vals if v is not None)) if num and any(
                v is not None for v in vals) else (0, 1)
            for c in p["curves"]:
                y = np.array([np.nan if v is None else v for v in c["values"]])
                if num and _num(c["group"]) is not None:
                    col = plt.cm.viridis((_num(c["group"]) - lo) / ((hi - lo) or 1))
                else:
                    col = colours.get(c["group"] or ("all scans" if not res["by"] or num else "(no value)"), "#999")
                ax.plot(x, y, color=col, lw=0.6, alpha=0.35)
        for g in p["groups"]:
            m = np.array([np.nan if v is None else v for v in g["mean"]])
            lo_ = np.array([np.nan if v is None else v for v in g["lo"]])
            hi_ = np.array([np.nan if v is None else v for v in g["hi"]])
            col = "#222" if res["numeric_by"] else colours[g["name"]]
            ax.fill_between(x, lo_, hi_, color=col, alpha=0.2, lw=0)
            ax.plot(x, m, color=col, lw=2, label=f"{g['name']} (n = {g['n_scans']})")
        if res["view"] == "asym":
            ax.axhline(0, color="#888", lw=0.8)
        ax.set_title(p["title"], fontsize=10)
        ax.set_xlabel(f"node ({d['start']} → {d['end']})")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(0, len(x) - 1)
    axs[0][0].set_ylabel(f"asymmetry index ({res['metric']})" if res["view"] == "asym" else res["metric"])
    axs[0][-1].legend(frameon=False, fontsize=8)
    if res["numeric_by"] and individual:
        vals = [v for v in (_num(c["group"]) for p in panels for c in p["curves"]) if v is not None]
        if vals:
            sm = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(min(vals), max(vals)))
            fig.colorbar(sm, ax=axs[0][-1], fraction=0.04, pad=0.02).set_label(res["by"], fontsize=8)
    fig.text(0.01, 0.005, "thick lines: group mean; bands: 95 % confidence interval of the mean"
             + ("; thin lines: scans" if individual else "")
             + ("; unreliable nodes left out" if res["reliable_only"] else "")
             + "".join(f"; {n} scan(s) of {b} turned round to match" for b, n in
                       (res["geometry"].get("scans_reversed") or {}).items() if n), fontsize=6.5, color="#555")
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    path = Path(path)
    fig.savefig(str(path), dpi=dpi)
    plt.close(fig)
    return path


def cohort_main(a) -> int:
    from .gui.server import Workspace
    ws = Workspace(Path(a.workspace).expanduser())
    if not a.bundle:
        o = options(ws, a.sample)
        for k, v in o["sources"].items():
            print(f"{k}: {v['scans']} scans; metrics {', '.join(v['metrics'])}\n  bundles: {', '.join(v['bundles'])}")
        print("participant columns:", ", ".join(o["columns"]) or "none")
        return 0
    src = a.source or next(iter(options(ws, a.sample)["sources"]), None)
    if src is None:
        print("error: no tract profiles in this sample")
        return 2
    res = profiles(ws, src, a.bundle, a.metric, a.sample, a.by or "", a.view, not a.all_nodes)
    if not res["scans"]:
        print(f"error: no scan has {a.bundle} / {a.metric} in {src}")
        return 2
    if a.out:
        print(figure(res, a.out, not a.no_individual))
    if a.csv:
        Path(a.csv).write_text(summary_csv(res), encoding="utf-8")
        print(a.csv)
    return 0

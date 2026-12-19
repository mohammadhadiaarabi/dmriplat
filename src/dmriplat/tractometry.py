"""Tract profiles: microstructure sampled along TractSeg or AutoTrack bundles.

Written from the published methods, not from any implementation:

* Yeatman JD et al., "Tract profiles of white matter properties: automating fiber-tract
  quantification", PLoS ONE 2012;7:e49790 (AFQ): bundles cleaned of outlier streamlines
  (Mahalanobis distance from the bundle core, length), streamlines resampled to N nodes and
  oriented consistently, and each node's value a weighted mean in which a streamline's weight
  falls off as a Gaussian of its Mahalanobis distance from the core.
* Chandio BQ et al., "Bundle analytics, a computational framework for investigating the
  shapes and profiles of brain pathways across populations", Sci Rep 2020;10:17149 (BUAN):
  every point of every streamline is assigned to its nearest node of the bundle's centroid,
  so partial streamlines still contribute to the part of the bundle they cover.

Here the core is built AFQ-style (iterative mean of oriented, resampled streamlines), points
are assigned to core nodes BUAN-style, and each point is weighted by a Gaussian of its
Mahalanobis distance from the node (covariance of the points assigned to that node).
Profiles run in a fixed anatomical direction — along the bundle's dominant MNI axis, from
left to right, posterior to anterior or inferior to superior — so node k means the same place
in every subject.

TractSeg (Wasserthal 2018) gives bundle *masks*; streamlines are tracked inside each mask
(seeded in the mask, stopped at its border, on the same peaks), as TractSeg's own
tractometry also needs streamlines. AutoTrack bundles are used as they are.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import nibabel as nib
import numpy as np

N_NODES = 100
RELIABLE_STREAMLINES = 10   # nodes covered by fewer streamlines are flagged (ok = 0) in profiles.tsv
SKIP = ("mask", "_S0", "residual", "colour", "_V1", "tensor", "provenance", "response", "tissue")
MAJOR = ("AF_left", "AF_right", "CST_left", "CST_right", "IFO_left", "IFO_right", "ILF_left", "ILF_right",
         "UF_left", "UF_right", "SLF_II_left", "SLF_II_right", "CC_7", "CC_2")


# ----------------------------------------------------------------------------- geometry
def resample(s: np.ndarray, n: int = N_NODES) -> np.ndarray:
    """``n`` points equally spaced along the arc length."""
    s = np.asarray(s, float)
    if len(s) < 2:
        return np.repeat(s[:1], n, 0)
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(s, axis=0), axis=1))]
    if t[-1] == 0:
        return np.repeat(s[:1], n, 0)
    q = np.linspace(0, t[-1], n)
    return np.stack([np.interp(q, t, s[:, i]) for i in range(3)], 1)


def length(s) -> float:
    return float(np.linalg.norm(np.diff(np.asarray(s), axis=0), axis=1).sum()) if len(s) > 1 else 0.0


def _orient_to(R: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Flip each resampled streamline (k, n, 3) whose reversed copy is closer to ``ref``."""
    d = np.linalg.norm(R - ref, axis=2).mean(1)
    f = np.linalg.norm(R[:, ::-1] - ref, axis=2).mean(1)
    flip = f < d
    R = R.copy()
    R[flip] = R[flip, ::-1]
    return R, flip


def core(streams: list, n: int = N_NODES, to_mni: np.ndarray | None = None, iterations: int = 4):
    """Oriented resampled streamlines (k, n, 3), the flip applied to each, and the core (n, 3).

    The core is the mean of the longest quarter of the oriented streamlines (partial
    streamlines would shorten it), re-estimated a few times; its direction is then fixed by the dominant
    axis of its end-to-end vector in MNI space (``to_mni``: subject world → MNI, 4×4)."""
    R = np.stack([resample(s, n) for s in streams])
    L = np.array([length(s) for s in streams])
    long_ = L >= np.percentile(L, 75)
    ref = R[np.argmax(L)]
    flip = np.zeros(len(R), bool)
    for _ in range(iterations):
        Ro, flip = _orient_to(R, ref)
        ref = Ro[long_].mean(0)
    T = np.asarray(to_mni) if to_mni is not None else np.eye(4)
    ends = np.array([ref[0], ref[-1]]) @ T[:3, :3].T + T[:3, 3]
    xs = ref @ T[0, :3] + T[0, 3]
    e = ends[1] - ends[0]
    if xs.min() < -10 and xs.max() > 10 and ends[0, 0] * ends[1, 0] < 0:
        ax = 0                               # commissural (ends on both sides): always left → right
    else:
        ax = int(np.argmax(np.abs(e)))
    if e[ax] < 0:                            # run towards +x (right), +y (anterior), +z (superior)
        ref, Ro, flip = ref[::-1], Ro[:, ::-1], ~flip
    return Ro, flip, ref


def clean(streams: list, n: int = N_NODES, max_dist: float = 5.0, max_len_z: float = 4.0, iterations: int = 5,
          min_keep: int = 20, to_mni=None) -> np.ndarray:
    """AFQ-style outlier removal: drop streamlines farther than ``max_dist`` (Mahalanobis, at
    any node) from the core or with lengths more than ``max_len_z`` SD from the mean. Returns
    the indices kept."""
    keep = np.arange(len(streams))
    if len(streams) < min_keep:
        return keep
    L = np.array([length(s) for s in streams])
    for _ in range(iterations):
        R, _, c = core([streams[i] for i in keep], n, to_mni)
        md = np.zeros((len(keep), n))
        for j in range(n):
            X = R[:, j] - R[:, j].mean(0)
            cov = np.cov(X.T) + np.eye(3) * 1e-3
            md[:, j] = np.sqrt(np.einsum("ki,ij,kj->k", X, np.linalg.inv(cov), X))
        lz = np.abs(L[keep] - L[keep].mean()) / (L[keep].std() + 1e-9)
        ok = (md.max(1) <= max_dist) & (lz <= max_len_z)
        if ok.all() or ok.sum() < min_keep:
            break
        keep = keep[ok]
    return keep


# ----------------------------------------------------------------------------- profiles
def sample(data: np.ndarray, affine: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Trilinear interpolation of a 3D map at world points (NaN outside the volume, and where most of
    the interpolation weight falls on voxels without a value)."""
    from scipy import ndimage
    ijk = (pts - affine[:3, 3]) @ np.linalg.inv(affine[:3, :3]).T
    ok = np.isfinite(data)
    if ok.all():
        v = ndimage.map_coordinates(data.astype(np.float32), ijk.T, order=1, mode="nearest")
    else:   # NaN = no value (e.g. FW-corrected FA in free water): interpolate the valid voxels only
        num = ndimage.map_coordinates(np.where(ok, data, 0).astype(np.float32), ijk.T, order=1, mode="nearest")
        den = ndimage.map_coordinates(ok.astype(np.float32), ijk.T, order=1, mode="nearest")
        v = np.where(den > 0.5, num / np.maximum(den, 1e-6), np.nan)
    out = np.all((ijk > -0.5) & (ijk < np.array(data.shape) - 0.5), 1)
    v[~out] = np.nan
    return v


def profile(streams: list, maps: dict, n: int = N_NODES, to_mni=None, min_streamlines: int = 5) -> dict:
    """Profiles of every map along the bundle.

    ``maps``: name → (3D array, affine). Returns {"core": (n, 3), "values": {name: (n,)},
    "streamlines_per_node": (n,), "flip": per-streamline orientation}. Nodes covered by fewer
    than ``min_streamlines`` streamlines are NaN."""
    from scipy.spatial import cKDTree
    _, flip, c = core(streams, n, to_mni)
    pts = np.concatenate(streams).astype(float)
    sid = np.repeat(np.arange(len(streams)), [len(s) for s in streams])
    _, node = cKDTree(c).query(pts)
    w = np.zeros(len(pts))
    cover = np.zeros(n, int)
    for j in range(n):
        sel = node == j
        if not sel.any():
            continue
        cover[j] = len(np.unique(sid[sel]))
        X = pts[sel] - c[j]
        cov = np.cov(X.T) + np.eye(3) * 1e-2 if sel.sum() > 3 else np.eye(3)
        m2 = np.einsum("ki,ij,kj->k", X, np.linalg.inv(cov), X)
        w[sel] = np.exp(-0.5 * m2) * (m2 <= 25)       # beyond 5 SD: no weight
    values = {}
    for name, (data, aff) in maps.items():
        v = sample(data, aff, pts)
        ok = np.isfinite(v) & (w > 0)
        num = np.bincount(node[ok], weights=w[ok] * v[ok], minlength=n)
        den = np.bincount(node[ok], weights=w[ok], minlength=n)
        with np.errstate(invalid="ignore", divide="ignore"):
            prof = num / den
        prof[(cover < min_streamlines) | (den == 0)] = np.nan
        values[name] = prof
    return {"core": c, "values": values, "streamlines_per_node": cover, "flip": flip}


# ----------------------------------------------------------------------------- inputs
def find_maps(dirs, names=None) -> dict:
    """Scalar maps (3D NIfTI) in the TENSOR / MICRO folders: metric name → path. The name is
    what follows the common file prefix (FA, MD, DTI_FA, FW_F, NODDI_NDI, DKI_MK, …)."""
    files = []
    for d in dirs:
        d = Path(d)
        if d.is_dir():
            files += [f for f in sorted(d.glob("*.nii*")) if not any(k in f.name for k in SKIP)]
    out = {}
    stems = [f.name.split(".nii")[0] for f in files]
    if not stems:
        return out
    pre = stems[0]
    for s in stems[1:]:
        while not s.startswith(pre):
            pre = pre[:-1]
    pre = pre[:pre.rfind("_") + 1] if "_" in pre else ""
    names_all = [s[len(pre):] or s for s in stems]
    for f, s, name in zip(files, stems, names_all):
        if name.startswith("DTI_") and name[4:] in names_all:   # MICRO's DTI maps repeat TENSOR's
            continue
        img = nib.load(str(f))
        if len(img.shape) == 3 and name not in out and (not names or name in names):
            out[name] = str(f)
    return out


def bundle_streamlines_from_mask(vec, met, brain, affine, bmask, threshold, n: int = 2000, seed: int = 0,
                                 min_frac: float = 0.5, margin: int = 2, workers=1):
    """Streamlines inside one TractSeg bundle mask: seeded in the mask and stopped at its
    border (``margin`` voxels), so the mask is the anatomical constraint and ``threshold`` can
    be low (callers pass 0.3 × the whole-brain rule: with the usual threshold, the left arcuate
    of a test subject reached a median of 27 mm instead of 48 mm). Streamlines shorter than
    ``min_frac`` × the bundle's 95th-percentile length are dropped (fragments)."""
    from scipy import ndimage
    from .tracking import TrackingParams, track
    m = ndimage.binary_dilation(bmask, iterations=margin) & brain
    if bmask.sum() < 20:
        return []
    res = track(vec, met, m, affine, TrackingParams(n_tracts=n, threshold=threshold, min_length_mm=10.0,
                                                    max_length_mm=250.0, max_seeds=40 * n, batch=2000, seed=seed),
                seed_mask=bmask, workers=workers)
    s = res.streamlines
    if not s:
        return []
    L = np.array([length(x) for x in s])
    return [x for x, l in zip(s, L) if l >= min_frac * np.percentile(L, 95)]


# ----------------------------------------------------------------------------- run
def run_tractometry(out_dir, maps: dict, *, tractseg_dir=None, autotrack_dir=None, peaks_path=None, mask_path=None,
                    to_mni=None, n_nodes: int = N_NODES, n_streamlines: int = 2000, bundles=None,
                    log=print, workers=None) -> dict:
    """Profiles for every bundle of one TractSeg (``tractseg_dir``, needs ``peaks_path`` and
    ``mask_path``) or AutoTrack (``autotrack_dir``) result. ``maps``: name → NIfTI path.
    Writes profiles.tsv (long: bundle, node, metric, value, streamlines), one wide CSV per
    metric (bundles × nodes), bundles/<name>.tck for TractSeg, cores.json and a figure."""
    from .tracking import default_threshold, load_streamlines, save_streamlines
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    M = {}
    for k, p in maps.items():
        img = nib.load(str(p))
        M[k] = (np.asarray(img.dataobj, np.float32), img.affine)
    if to_mni is None:
        for d in (tractseg_dir, autotrack_dir):
            if d and (Path(d) / "subject_to_MNI_world.txt").exists():
                to_mni = np.loadtxt(Path(d) / "subject_to_MNI_world.txt")
    sources = {}
    if tractseg_dir:
        td = Path(tractseg_dir)
        seg_img = nib.load(str(td / "bundle_segmentations.nii.gz"))
        seg = np.asarray(seg_img.dataobj)
        names = (td / "bundle_names.txt").read_text(encoding="utf-8").split()
        pk = nib.load(str(peaks_path))
        vec = np.asarray(pk.dataobj, np.float32)
        vec = vec.reshape(vec.shape[:3] + (-1, 3))
        met = np.linalg.norm(np.nan_to_num(vec), axis=-1)
        brain = np.asarray(nib.load(str(mask_path)).dataobj) > 0
        thr = 0.3 * default_threshold(met[..., 0], brain, 0.6)
        (out / "bundles").mkdir(exist_ok=True)

        def ts_streams(i, name):
            f = out / "bundles" / f"{name}.tck"
            if f.exists():
                return load_streamlines(f)
            s = bundle_streamlines_from_mask(vec, met, brain, pk.affine, seg[..., i] > 0, thr, n_streamlines,
                                             workers=workers or 1)
            save_streamlines(s, f)
            return s
        for i, name in enumerate(names):
            sources[name] = (lambda i=i, name=name: ts_streams(i, name))
    at_flags = {}
    if autotrack_dir and (Path(autotrack_dir) / "autotrack.json").exists():
        try:
            at_flags = json.loads((Path(autotrack_dir) / "autotrack.json").read_text(encoding="utf-8")).get("flagged", {}) or {}
        except (OSError, ValueError):
            at_flags = {}
    if autotrack_dir:
        for f in sorted(Path(autotrack_dir).glob("*.tck")):
            sources[f.stem] = (lambda f=f: load_streamlines(f))
    if bundles:
        sources = {k: v for k, v in sources.items() if k in set(bundles)}
    rows, cores, summary = [], {}, {}
    for name, get in sources.items():
        s = [np.asarray(x, float) for x in get() if len(x) > 2]
        if len(s) < 10:
            summary[name] = {"streamlines": len(s), "status": "too few streamlines"}
            log(f"  {name}: {len(s)} streamlines, skipped")
            continue
        keep = clean(s, n_nodes, to_mni=to_mni)
        n_before = len(s)
        s = [s[i] for i in keep]
        p = profile(s, M, n_nodes, to_mni)
        cores[name] = np.round(p["core"], 2).tolist()
        for k, v in p["values"].items():
            for j in range(n_nodes):
                rows.append((name, j, k, v[j], int(p["streamlines_per_node"][j])))
        cov = p["streamlines_per_node"]
        if name in at_flags:
            log(f"  [NOTE] {name}: AutoTrack flagged this bundle ({'; '.join(at_flags[name])}); its profile is kept but marked")
        first = next(iter(p["values"].values()))
        summary[name] = {"streamlines": len(s), "removed_outliers": n_before - len(s),
                         "autotrack_flags": at_flags.get(name, []),
                         "nan_nodes": int((~np.isfinite(first)).sum()),
                         "low_coverage_nodes": int((cov < RELIABLE_STREAMLINES).sum()),
                         "length_mm": round(float(np.median([length(x) for x in s])), 1),
                         **{f"mean_{k}": (round(float(np.nanmean(v)), 5) if np.isfinite(v).any() else None)
                            for k, v in p["values"].items()}}
        log(f"  {name}: {len(s)} streamlines, " + ", ".join(
            f"{k} {np.nanmean(v):.3g}" for k, v in list(p["values"].items())[:3] if np.isfinite(v).any()))
    with open(out / "profiles.tsv", "w", encoding="utf-8") as f:
        f.write("bundle\tnode\tmetric\tvalue\tstreamlines\tok\n")
        for r in rows:
            ok = int(np.isfinite(r[3]) and r[4] >= RELIABLE_STREAMLINES)
            f.write(f"{r[0]}\t{r[1]}\t{r[2]}\t{'' if not np.isfinite(r[3]) else f'{r[3]:.6g}'}\t{r[4]}\t{ok}\n")
    flagged = {b: (v["nan_nodes"], v["low_coverage_nodes"]) for b, v in summary.items()
               if "status" not in v and (v["nan_nodes"] or v["low_coverage_nodes"])}
    if flagged:
        log(f"  [NOTE] {len(flagged)} bundle(s) have nodes without a value or with fewer than {RELIABLE_STREAMLINES} "
            f"streamlines (ok = 0 in profiles.tsv; drop them in group statistics): "
            + ", ".join(f"{b} ({n} empty, {c} low)" for b, (n, c) in list(flagged.items())[:8])
            + (" …" if len(flagged) > 8 else ""))
    for k in M:
        with open(out / f"profiles_{k}.csv", "w", encoding="utf-8") as f:
            f.write("bundle," + ",".join(f"n{j}" for j in range(n_nodes)) + "\n")
            for name in cores:
                v = {r[1]: r[3] for r in rows if r[0] == name and r[2] == k}
                f.write(name + "," + ",".join("" if not np.isfinite(v[j]) else f"{v[j]:.6g}" for j in range(n_nodes)) + "\n")
    (out / "cores.json").write_text(json.dumps({"to_mni": None if to_mni is None else np.asarray(to_mni).tolist(),
                                                "cores_world_mm": cores}) + "\n", encoding="utf-8")
    rep = {"nodes": n_nodes, "metrics": list(M), "bundles": summary, "source": "tractseg" if tractseg_dir else "autotrack",
           "seconds": round(time.time() - t0, 1),
           "method": "AFQ-style cleaning and core (Yeatman 2012), BUAN-style point-to-node assignment (Chandio 2020), "
                     "Gaussian Mahalanobis weights"}
    (out / "tractometry.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    try:
        figure(out, title=f"Streamline tract profiles ({Path(out).name})")
    except Exception as exc:  # the figure never blocks the numbers
        log(f"  (profile figure skipped: {exc})")
    return rep


def read_profiles(path) -> dict:
    """profiles.tsv → {(bundle, metric): (n,) array}."""
    d = {}
    lines = Path(path).read_text(encoding="utf-8").splitlines()[1:]
    for ln in lines:
        b, j, m, v = ln.split("\t")[:4]
        d.setdefault((b, m), {})[int(j)] = float(v) if v else np.nan
    return {k: np.array([v[j] for j in sorted(v)]) for k, v in d.items()}


def figure(out_dir, metrics=None, title: str = "Tract profiles") -> Path:
    """Heat maps (bundles × nodes) per metric and line profiles of the major bundles."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(out_dir)
    P = read_profiles(out / "profiles.tsv")
    allm = sorted({m for _, m in P}, key=lambda m: (m not in ("FA", "MD", "DTI_FA", "DTI_MD"), m))
    metrics = [m for m in (metrics or allm) if m in allm][:4]
    bundles = sorted({b for b, _ in P})
    major = [b for b in MAJOR if b in bundles] or bundles[:8]
    fig, ax = plt.subplots(2, len(metrics), figsize=(4.2 * len(metrics), 3 + 0.12 * len(bundles)),
                           squeeze=False, gridspec_kw={"height_ratios": [max(2, 0.12 * len(bundles)), 2.4]})
    for c, m in enumerate(metrics):
        A = np.array([P.get((b, m), np.full(N_NODES, np.nan)) for b in bundles])
        lo, hi = np.nanpercentile(A, [2, 98]) if np.isfinite(A).any() else (0, 1)
        im = ax[0, c].imshow(A, aspect="auto", cmap="viridis", vmin=lo, vmax=hi, interpolation="nearest")
        ax[0, c].set_yticks(range(len(bundles)))
        ax[0, c].set_yticklabels(bundles if c == 0 else [], fontsize=5)
        ax[0, c].set_title(m, fontsize=9)
        ax[0, c].set_xlabel("node", fontsize=7)
        fig.colorbar(im, ax=ax[0, c], fraction=0.04)
        cmap = plt.get_cmap("tab20")
        for i, b in enumerate(major):
            if (b, m) in P:
                ax[1, c].plot(P[(b, m)], lw=1, label=b, color=cmap(i % 20), ls="-" if i < 20 else "--")
        ax[1, c].set_xlabel("node (L→R, P→A or I→S)", fontsize=7)
        ax[1, c].set_ylabel(m, fontsize=7)
        ax[1, c].tick_params(labelsize=6)
    ax[1, -1].legend(fontsize=5, ncol=2, loc="best")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    f = out / "tract_profiles.png"
    fig.savefig(f, dpi=130)
    plt.close(fig)
    return f


def group(dirs, out_path, subjects=None) -> Path:
    """Stack subjects' profiles.tsv into one long table with a ``subject`` column."""
    out = Path(out_path)
    with open(out, "w", encoding="utf-8") as f:
        f.write("subject\tbundle\tnode\tmetric\tvalue\tstreamlines\tok\n")
        for i, d in enumerate(dirs):
            p = Path(d) / "profiles.tsv" if Path(d).is_dir() else Path(d)
            sid = subjects[i] if subjects else next((x for x in p.parts if x.startswith("sub-")), f"s{i + 1}")
            for ln in p.read_text(encoding="utf-8").splitlines()[1:]:
                if ln.count("\t") == 4:          # files from 0.15.0 have no ok column
                    n = ln.split("\t")
                    ln += "\t" + str(int(bool(n[3]) and int(n[4]) >= RELIABLE_STREAMLINES))
                f.write(f"{sid}\t{ln}\n")
    return out


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="dmri-tractometry", description="Tract profiles along TractSeg or AutoTrack bundles.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="profiles for one subject")
    r.add_argument("subject_dir", help="a dmriplat output folder (TENSOR, MICRO, TRACTSEG/AUTOTRACK, FOD/GQI)")
    r.add_argument("--source", default="all", help="tractseg, autotrack or all")
    r.add_argument("--nodes", type=int, default=N_NODES)
    r.add_argument("--streamlines", type=int, default=2000, help="streamlines tracked per TractSeg bundle")
    r.add_argument("--metrics", default="", help="comma list (default: every map in TENSOR and MICRO)")
    r.add_argument("--bundles", default="")
    g = sub.add_parser("group", help="stack many subjects' profiles into one table")
    g.add_argument("dirs", nargs="+")
    g.add_argument("-o", "--out", required=True)
    c = sub.add_parser("cohort", help="profiles of one bundle across a study workspace: figure and CSV "
                                      "(without --bundle: list what is available)")
    c.add_argument("workspace", help="dmriplat workspace folder (the GUI's)")
    c.add_argument("--bundle", help="e.g. AF_left")
    c.add_argument("--metric", default="FA")
    c.add_argument("--source", help="profile run, e.g. tractseg_csd (default: the first one)")
    c.add_argument("--by", help="participant column to group (or, numeric, colour) the scans by, e.g. group")
    c.add_argument("--view", choices=["bundle", "lr", "asym"], default="bundle",
                   help="bundle; lr: left and right side by side; asym: asymmetry index (L − R) / mean")
    c.add_argument("--sample", choices=["analysis", "processed"], default="analysis")
    c.add_argument("--all-nodes", action="store_true", help="keep nodes flagged unreliable (ok = 0)")
    c.add_argument("--no-individual", action="store_true", help="group means and bands only")
    c.add_argument("-o", "--out", help="figure file (.png, .svg, .pdf)")
    c.add_argument("--csv", help="write the plotted group means and 95 %% intervals here")
    a = ap.parse_args(argv)
    if a.cmd == "cohort":
        from .tract_cohort import cohort_main
        return cohort_main(a)
    if a.cmd == "group":
        print(group(a.dirs, a.out))
        return 0
    sd = Path(a.subject_dir)
    maps = find_maps([sd / "TENSOR", sd / "MICRO"], [m for m in a.metrics.split(",") if m] or None)
    mask = next(iter(sorted((sd / "TENSOR").glob("*_mask.nii*"))), None)
    peaks = {"csd": next(iter(sorted((sd / "FOD").glob("*_peaks.nii*"))), None),
             "gqi": next(iter(sorted((sd / "GQI").glob("*peaks*.nii*"))), None)}
    bl = [b for b in a.bundles.split(",") if b] or None
    for kind in ("tractseg", "autotrack"):
        if a.source not in ("all", kind):
            continue
        for d in sorted((sd / kind.upper()).glob("*")) if (sd / kind.upper()).is_dir() else []:
            if not d.is_dir() or d.name not in peaks:
                continue
            print(f"── tract profiles: {kind} ({d.name})")
            run_tractometry(sd / "TRACTOMETRY" / f"{kind}_{d.name}", maps, bundles=bl, n_nodes=a.nodes,
                            n_streamlines=a.streamlines,
                            **({"tractseg_dir": d, "peaks_path": peaks[d.name], "mask_path": mask} if kind == "tractseg"
                               else {"autotrack_dir": d}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

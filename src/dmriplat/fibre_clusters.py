"""Fibre clusters: every streamline of a whole-brain tractogram sorted into named tracts.

TractCloud (Xue et al., MICCAI 2023) is a small network that compares a streamline with its
neighbours and with a sample of the whole brain, and names its fibre cluster in the ORG atlas
(Zhang et al. 2018: 800 clusters, curated into 42 tracts, eight of them superficial white matter).
The brain does not have to be aligned to a template first.

dmriplat runs the original weights with NumPy; no PyTorch is needed. The network takes the largest
value over the neighbours, so the multiplication by the weights can be done once per streamline
instead of once per pair: the same result, with much less work. Differences from TractCloud's
command-line tool: the brain sample has 500 streamlines, as in training (the tool uses 80), the
scores of three random samples are added, streamlines shorter than 40 mm are left out (the atlas
has almost none), and tracts are split into left and right.

``dmri-models install tractcloud`` downloads the weights (8 MB; 3D Slicer licence, research use).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import pickle
import sys
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

URL = "https://github.com/SlicerDMRI/TractCloud/releases/download/v1.0.0/TrainedModel.tar.gz"
SHA256 = "973911c073349f8b121ef67a4d378af17e7f7252883bed37588cec8ffa7c3a7d"
MEMBER = "best_tract_f1_model.pth"
DATA = Path(__file__).parent / "data" / "tractcloud"

N_POINTS, K_LOCAL, K_POINT = 15, 20, 5
LOCAL_POOL = 10_000        # streamlines per brain in training: neighbours are looked for among as many
GLOBAL_POOL = 500
DRAWS = 3
MIN_LENGTH = 40.0          # mm; the atlas was made from streamlines of at least 40 mm
MIN_STREAMLINES = 10       # a tract with fewer gives no averages
UNSIDED = {"MCP", "Intra-CBLM-I-P", "Intra-CBLM-PaT"}     # besides the commissural tracts
GROUPS = ("association", "projection", "commissural", "cerebellar", "superficial")


def atlas() -> dict:
    return json.loads((DATA / "tracts.json").read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------- weights
def model_dir() -> Path:
    return Path(os.environ.get("DMRIPLAT_MODELS", Path.home() / ".dmriplat" / "models")) / "tractcloud"


def model_path() -> Path:
    return model_dir() / "tractcloud.npz"


def installed() -> bool:
    return model_path().exists()


def read_pth(path) -> dict:
    """Arrays of a PyTorch weight file without PyTorch. Only plain tensors are accepted: nothing in
    the file can run code."""
    z = zipfile.ZipFile(path)
    root = next(n for n in z.namelist() if n.endswith("data.pkl"))[:-len("data.pkl")]
    kinds = {"FloatStorage": "<f4", "LongStorage": "<i8"}

    class Weights(dict):
        pass

    class Reader(pickle.Unpickler):
        def find_class(self, module, name):
            if (module, name) == ("collections", "OrderedDict"):
                return Weights
            if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
                return lambda st, off, size, stride, *a: np.lib.stride_tricks.as_strided(
                    st[off:], size, [s * st.itemsize for s in stride]).copy()
            if module == "torch" and name in kinds:
                return kinds[name]
            raise pickle.UnpicklingError(f"unexpected content in the weight file: {module}.{name}")

        def persistent_load(self, pid):
            _, kind, key, _, _ = pid
            return np.frombuffer(z.read(f"{root}data/{key}"), kind)
    return dict(Reader(io.BytesIO(z.read(root + "data.pkl"))).load())


def install(source=None, log=print) -> Path:
    """``source``: a downloaded TrainedModel.tar.gz (otherwise it is downloaded)."""
    if source:
        raw = Path(source).read_bytes()
    else:
        log("downloading the TractCloud weights (8 MB)")
        with urllib.request.urlopen(urllib.request.Request(URL, headers={"User-Agent": "dmriplat"}), timeout=300) as r:
            raw = r.read()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("the TractCloud weights are not the expected file (damaged or changed download); nothing was installed")
    with tarfile.open(fileobj=io.BytesIO(raw)) as t:
        m = next(x for x in t.getmembers() if x.name.endswith(MEMBER))
        w = read_pth(io.BytesIO(t.extractfile(m).read()))
    d = model_dir()
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / "tmp.npz"
    np.savez(tmp, **{k: v for k, v in w.items() if v.dtype.kind == "f"})
    os.replace(tmp, model_path())
    (d / "LICENSE.txt").write_text((DATA / "LICENSE.txt").read_text(encoding="utf-8"), encoding="utf-8")
    (d / "NOTICE.txt").write_text(
        "TractCloud weights: Xue et al., MICCAI 2023, doi:10.1007/978-3-031-43993-3_40; 3D Slicer licence (LICENSE.txt): "
        f"research use, clinical applications are neither recommended nor advised.\nSource: {URL}\n"
        "Modified: stored as a NumPy file by dmriplat, values unchanged.\n", encoding="utf-8")
    log("TractCloud installed (3D Slicer licence: for research, not for clinical use)")
    return d


def fold(w: dict) -> dict:
    """Each layer with its batch normalisation folded in: (matrix, offset)."""
    def bn(name, W, b=0.0):
        s = w[name + ".weight"] / np.sqrt(w[name + ".running_var"] + 1e-5)
        return (W * s[:, None]).T.astype(np.float32), ((b - w[name + ".running_mean"]) * s + w[name + ".bias"]).astype(np.float32)
    out = {f"conv{i}": bn(f"bn{i}", w[f"conv{i}.0.weight"].reshape(w[f"conv{i}.0.weight"].shape[:2])) for i in range(1, 6)}
    out["lin1"] = bn("bn6", w["linear1.weight"])
    out["lin2"] = bn("bn7", w["linear2.weight"], w["linear2.bias"])
    out["lin3"] = (w["linear3.weight"].T.astype(np.float32), w["linear3.bias"].astype(np.float32))
    return out


# ----------------------------------------------------------------------------- network
def _act(x):
    return np.maximum(x, 0.2 * x)


def _mul(x, W):
    """x @ W as one matrix product (much faster than one small product per streamline)."""
    return (x.reshape(-1, x.shape[-1]) @ W).reshape(*x.shape[:-1], W.shape[1])


def _edge(x, W, b):
    """Edge convolution. The network takes, for each point i and its neighbours j, the largest value of
    act(W1·(xj − xi) + W2·xi + b). act always rises, so this equals act(max_j W1·xj + (W2 − W1)·xi + b):
    each point is multiplied once instead of once per pair."""
    n, p, c = x.shape
    q = (x * x).sum(-1)
    d = q[:, :, None] + q[:, None] - 2 * np.matmul(x, x.transpose(0, 2, 1))
    j = np.argpartition(d, K_POINT - 1, axis=-1)[..., :K_POINT]
    y = _mul(x, W[:c])
    m = y.reshape(n * p, -1)[(j + np.arange(n)[:, None, None] * p).reshape(n * p, K_POINT)].max(1).reshape(n, p, -1)
    return _act(m + _mul(x, W[c:] - W[:c]) + b)


def forward(net: dict, x, local, glob) -> np.ndarray:
    """Scores (n, classes). ``x``: (n, 15, 3); ``local``: (n, 15, 64), the largest first-layer value
    over the neighbours; ``glob``: (15, 64), the same over the whole-brain sample."""
    W, b = net["conv1"]
    f = [_act(np.maximum(local, glob[None]) + _mul(x, W[3:] - W[:3]) + b)]
    for i in (2, 3, 4):
        f.append(_edge(f[-1], *net[f"conv{i}"]))
    W, b = net["conv5"]
    y = _act(_mul(np.concatenate(f, -1), W) + b)
    y = np.concatenate([y.max(1), y.mean(1)], -1)
    for k in ("lin1", "lin2"):
        y = _act(y @ net[k][0] + net[k][1])
    return y @ net["lin3"][0] + net["lin3"][1]


def neighbours(x, pool, k=K_LOCAL):
    """The k streamlines of ``pool`` nearest to each of ``x`` (point by point, same direction)."""
    a, b = x.reshape(len(x), -1), pool.reshape(len(pool), -1)
    k = min(k, len(b))
    d = (b * b).sum(1)[None] - 2 * (a @ b.T)
    return np.argpartition(d, k - 1, axis=1)[:, :k]


def classify(points: np.ndarray, net: dict, centre, draws: int = DRAWS, seed: int = 0, batch: int = 250, log=None) -> np.ndarray:
    """Class 0–1599 of each streamline (n, 15, 3; world mm). 0–799: a cluster of the atlas;
    800–1599: resembles that cluster but is anatomically implausible."""
    x = (points - points.mean(0) + np.asarray(centre)).astype(np.float32)
    rng, W = np.random.default_rng(seed), net["conv1"][0][:3]
    pools = []
    for _ in range(draws):
        near = x[np.sort(rng.choice(len(x), min(LOCAL_POOL, len(x)), replace=False))]
        glob = x[rng.choice(len(x), GLOBAL_POOL, replace=len(x) < GLOBAL_POOL)]
        pools.append((near, near @ W, (glob @ W).max(0)))
    out, t0, told = np.empty(len(x), np.int32), time.time(), 0
    for s in range(0, len(x), batch):
        y = x[s:s + batch]
        out[s:s + batch] = sum(forward(net, y, f[neighbours(y, near)].max(1), g) for near, f, g in pools).argmax(1)
        if log and time.time() - t0 - told > 30:
            told = time.time() - t0
            log(f"  {min(s + batch, len(x)):,} of {len(x):,} streamlines")
    return out


# ----------------------------------------------------------------------------- streamlines
def resample(streams) -> tuple[np.ndarray, np.ndarray]:
    """(n, 15, 3) equally spaced points, and the lengths in mm."""
    pts, ln = np.zeros((len(streams), N_POINTS, 3)), np.zeros(len(streams))
    for i, s in enumerate(streams):
        s = np.asarray(s, float)
        if len(s) < 2:
            pts[i] = s[0] if len(s) else 0
            continue
        d = np.r_[0, np.cumsum(np.sqrt((np.diff(s, axis=0) ** 2).sum(1)))]
        t = np.linspace(0, d[-1], N_POINTS)
        for k in range(3):
            pts[i, :, k] = np.interp(t, d, s[:, k])
        ln[i] = d[-1]
    return pts, ln


def mid_plane(fa: np.ndarray, affine: np.ndarray):
    """Function giving the signed distance (mm) of world points from the brain's own mid-plane,
    negative on the left. The FA map is aligned to its mirror image; points that this leaves in
    place are the mid-plane. No template is needed."""
    from .register import centre_of_mass_world, correlation_ratio, register
    x0 = centre_of_mass_world(fa, affine)[0]
    F = np.diag([-1.0, 1, 1, 1])
    F[0, 3] = 2 * x0
    r = register(fa, affine, fa, F @ affine, dof=6, fixed_mask=fa > 0.05, metric=correlation_ratio)
    M = F @ r.matrix                       # a point → the matching point in the other hemisphere

    def side(p):
        return (p[..., 0] - (p @ M[0, :3] + M[0, 3])) / 2
    side.matrix = M
    return side


def _sided(tract: str, group: str) -> bool:
    return group != "commissural" and tract not in UNSIDED


# ----------------------------------------------------------------------------- one scan
def run_clusters(tractogram, fa_path, out_dir, maps: dict | None = None, *, min_length: float = MIN_LENGTH,
                 log=print) -> dict:
    """FIBRE_CLUSTERS/: one .tck per tract and side, tracts.tsv (streamlines, length, volume, average of
    each map), streamlines.tsv.gz (tract and cluster of every streamline), a figure and clusters.json."""
    import gzip
    import nibabel as nib
    from .tracking import load_streamlines, save_streamlines
    from .tractometry import sample
    if not installed():
        raise RuntimeError("TractCloud is not installed (Models tab, or: dmri-models install tractcloud)")
    t0 = time.time()
    out, at = Path(out_dir), atlas()
    log("── fibre clusters (TractCloud)")
    streams = load_streamlines(tractogram)
    pts, ln = resample(streams)
    use = np.flatnonzero(ln >= min_length)
    log(f"  {len(streams):,} streamlines, {len(use):,} of at least {min_length:g} mm")
    if len(use) < 2000:
        raise ValueError(f"only {len(use)} streamlines of at least {min_length:g} mm: fibre clusters need a whole-brain "
                         "tractogram (2000 or more; 50,000 is a good number)")
    img = nib.load(str(fa_path))
    fa, A = np.nan_to_num(np.asarray(img.dataobj, np.float32)), img.affine
    with np.load(model_path()) as z:
        net = fold({k: z[k] for k in z.files})
    cls = classify(pts[use], net, at["centre"], log=log)
    plane = mid_plane(fa, A)
    dist = plane(pts[use])
    left = (dist < 0).mean(1)
    side = np.where(left > 0.8, "left", np.where(left < 0.2, "right", "both"))

    lut = np.full(1600, -1)
    names = list(at["tracts"])
    for i, t in enumerate(names):
        lut[at["tracts"][t]["clusters"]] = i
    tract = lut[cls]
    label = np.full(len(streams), "", object)
    label[ln < min_length] = "short"
    for i, c, t, s in zip(use, cls, tract, side):
        if c >= 800:
            label[i] = "implausible"
        elif t < 0:
            label[i] = "unnamed"
        elif not _sided(names[t], at["tracts"][names[t]]["group"]):
            label[i] = names[t]
        else:                                      # a one-sided tract whose streamline crosses the mid-plane
            label[i] = "implausible" if s == "both" else f"{names[t]}_{s}"

    out.mkdir(parents=True, exist_ok=True)
    tdir = out / "tracts"
    tdir.mkdir(exist_ok=True)
    for f in tdir.glob("*.tck"):
        f.unlink()
    vals = {}
    for k, p in (maps or {}).items():
        v = nib.load(str(p))
        d = np.asarray(v.dataobj, np.float32)
        if d.ndim == 3:
            vals[k] = (d, v.affine)
    vox = abs(np.linalg.det(A[:3, :3])) / 1000
    inv = np.linalg.inv(A)
    rows = []
    for t in names:
        g = at["tracts"][t]
        for n in ([f"{t}_left", f"{t}_right"] if _sided(t, g["group"]) else [t]):
            idx = np.flatnonzero(label == n)
            r = {"tract": n, "name": g["name"], "group": g["group"], "streamlines": len(idx),
                 "mean_length_mm": round(float(ln[idx].mean()), 1) if len(idx) else "", "volume_ml": ""}
            r.update({f"mean_{k}": "" for k in vals})
            if len(idx):
                save_streamlines([streams[i] for i in idx], tdir / f"{n}.tck")
                p = np.concatenate([np.asarray(streams[i], float) for i in idx])
                r["volume_ml"] = round(len(np.unique(np.rint(p @ inv[:3, :3].T + inv[:3, 3]).astype(int), axis=0)) * vox, 2)
                if len(idx) >= MIN_STREAMLINES:
                    for k, (d, a) in vals.items():
                        v = sample(d, a, p)
                        v = v[np.isfinite(v)]
                        r[f"mean_{k}"] = f"{float(v.mean()):.6g}" if len(v) else ""
            rows.append(r)
    with open(out / "tracts.tsv", "w", encoding="utf-8", newline="") as f:
        f.write("\t".join(rows[0]) + "\n")
        for r in rows:
            f.write("\t".join(str(x) for x in r.values()) + "\n")
    clu = np.full(len(streams), "", object)
    clu[use] = [f"{c % 800 + 1}" for c in cls]
    with gzip.open(out / "streamlines.tsv.gz", "wt", encoding="utf-8", newline="") as f:
        f.write("tract\tcluster\n")
        f.writelines(f"{a}\t{b}\n" for a, b in zip(label, clu))

    few = [r["tract"] for r in rows if r["streamlines"] < MIN_STREAMLINES]
    c = {k: int((label == k).sum()) for k in ("short", "implausible", "unnamed")}
    named = sum(r["streamlines"] for r in rows)
    warn = []
    if named < 0.3 * len(use):
        warn.append(f"only {100 * named / len(use):.0f} % of the streamlines could be named: look at the figure and at the tractogram")
    pair = {r["tract"]: r["streamlines"] for r in rows if r["group"] != "superficial"}
    lt, rt = (sum(v for k, v in pair.items() if k.endswith(s)) for s in ("_left", "_right"))
    if min(lt, rt) < 0.4 * max(lt, rt):
        warn.append(f"left and right are very different ({lt} and {rt} streamlines in the deep tracts): check the scan")
    for w in warn:
        log(f"[WARNING] {w}")
    rep = {"method": "TractCloud (Xue 2023), ORG atlas clusters (Zhang 2018)", "tractogram": str(tractogram),
           "streamlines": len(streams), "min_length_mm": min_length, "classified": len(use), "named": named, **c,
           "superficial": sum(r["streamlines"] for r in rows if r["group"] == "superficial"),
           "measures": list(vals), "min_streamlines": MIN_STREAMLINES, "few_streamlines": few,
           "comparisons": {"neighbours": K_LOCAL, "whole_brain": GLOBAL_POOL, "draws": DRAWS}, "warnings": warn,
           "seconds": round(time.time() - t0, 1),
           "note": "Streamline counts depend on the tracking and are not a number of axons. Superficial fibres shorter than "
                   f"{min_length:g} mm are not included. Research use only."}
    (out / "clusters.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    _figure(pts, label, rows, plane, out / "clusters.png")
    from .provenance import write_provenance
    write_provenance(out / "clusters", "bundles.clusters", [], {"weights_sha256": SHA256, "min_length_mm": min_length},
                     ["tractcloud", "org_atlas"])
    log(f"  {named:,} streamlines in {sum(r['streamlines'] > 0 for r in rows)} tracts ({rep['superficial']:,} superficial); "
        f"{c['implausible']:,} implausible, {c['unnamed']:,} in unnamed clusters; {rep['seconds']:.0f} s")
    return rep


def colours() -> dict:
    """One colour per tract (both sides alike), spread over the hues within deep and superficial tracts."""
    import colorsys
    at, out = atlas()["tracts"], {}
    for sup in (False, True):
        k = [t for t, g in at.items() if (g["group"] == "superficial") == sup]
        for i, t in enumerate(k):
            j = i * 13 % len(k) if len(k) % 13 else i
            out[t] = tuple(round(255 * v) for v in colorsys.hsv_to_rgb(j / len(k), (0.85, 0.6)[i % 2], (1.0, 0.85)[i // 2 % 2]))
    return out


def base(tract: str) -> str:
    return tract.removesuffix("_left").removesuffix("_right")


def _figure(pts, label, rows, plane, png, n_max: int = 9000) -> None:
    """Deep tracts (top) and superficial tracts (bottom) from the left, above and behind."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    col, rng = colours(), np.random.default_rng(0)
    fig, ax = plt.subplots(2, 3, figsize=(10, 8.2), facecolor="black", gridspec_kw={"width_ratios": [1.25, 1, 1]})
    for i, sup in enumerate((False, True)):
        k = {r["tract"] for r in rows if (r["group"] == "superficial") == sup and r["streamlines"]}
        idx = np.flatnonzero(np.isin(label.astype(str), list(k)))
        idx = rng.choice(idx, min(n_max, len(idx)), replace=False) if len(idx) else idx
        c = np.array([col[base(label[j])] for j in idx]).reshape(-1, 3) / 255
        for j, (view, keep) in enumerate((("left", (1, 2)), ("above", (0, 1)), ("front", (0, 2)))):
            a, q, cc = ax[i, j], idx, c
            if view == "left" and len(idx):              # the left hemisphere, so the right does not hide it
                m = np.median(plane(pts[idx]), axis=1) < 2
                q, cc = idx[m], c[m]
            a.set_facecolor("black")
            a.set_aspect("equal")
            a.set_xticks([])
            a.set_yticks([])
            if len(q):
                xy = pts[q][:, :, keep]
                a.add_collection(LineCollection(xy, colors=np.c_[cc, np.full(len(cc), 0.45)], linewidths=0.45, rasterized=True))
                lo, hi = pts[idx][:, :, keep].reshape(-1, 2).min(0), pts[idx][:, :, keep].reshape(-1, 2).max(0)
                a.set_xlim(lo[0] - 3, hi[0] + 3)
                a.set_ylim(lo[1] - 3, hi[1] + 3)
                if view == "left":
                    a.invert_xaxis()                     # seen from the left: the front is on the left
                else:
                    a.text(0.02, 0.5, "L", color="w", transform=a.transAxes, fontsize=9)
            if j == 0:
                a.set_title("Superficial white matter (left side)" if sup else "Deep tracts (left side and commissures)", color="w", fontsize=9)
            elif i == 0:
                a.set_title("from above" if view == "above" else "from behind", color="w", fontsize=9)
        have = [t for t in col if any(base(n) == t for n in k)]
        for j, t in enumerate(have):                     # colour key under each row
            fig.text(0.03 + 0.079 * (j % 12), (0.535, 0.03)[i] - 0.019 * (j // 12), t.replace("Intra-CBLM", "CBLM"),
                     color=np.array(col[t]) / 255, fontsize=7, va="top")
    fig.subplots_adjust(0.01, 0.045, 0.99, 0.965, 0.02, 0.24)
    fig.savefig(png, dpi=120, facecolor="black")
    plt.close(fig)


def find_tractogram(out_dir):
    """The scan's best whole-brain tractogram: anatomically constrained (connectome) first, then CSD, then GQI."""
    out = Path(out_dir)
    for pat in ("CONNECTOME/tractogram_*.tck", "TRACTOGRAPHY/*_csd.tck", "TRACTOGRAPHY/*_gqi.tck"):
        f = sorted(out.glob(pat))
        if f:
            return f[-1]
    return None


def cluster_scan(out_dir, fa, tractogram=None, log=print, min_length: float = MIN_LENGTH) -> dict:
    """run_clusters on a processed scan. Returns the record for pipeline.json."""
    from .tractometry import find_maps
    out = Path(out_dir)
    tck = tractogram or find_tractogram(out)
    if tck is None:
        raise ValueError("fibre clusters need a whole-brain tractogram: tick whole-brain tracking or the connectome")
    r = run_clusters(tck, fa, out / "FIBRE_CLUSTERS", find_maps([out / "TENSOR", out / "MICRO"]), min_length=min_length, log=log)
    return {"dir": str(out / "FIBRE_CLUSTERS"), "summary": str(out / "FIBRE_CLUSTERS" / "clusters.json"), "warnings": r["warnings"]}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="dmri-clusters", description="Sort the streamlines of a processed scan into 42 named tracts, "
                                "with superficial white matter (TractCloud; dmri-models install tractcloud).")
    p.add_argument("scan", help="the scan's output folder (with pipeline.json)")
    p.add_argument("--min-length", type=float, default=MIN_LENGTH, help="leave out shorter streamlines (mm; default 40, as in the atlas)")
    a = p.parse_args(argv)
    out = Path(a.scan)
    try:
        pj = json.loads((out / "pipeline.json").read_text(encoding="utf-8"))
        from .export import _resolve
        fa = _resolve(pj["steps"]["tensor"]["outputs"]["FA"] if "outputs" in pj["steps"]["tensor"] else pj["steps"]["tensor"]["FA"], out, "TENSOR")
        if fa is None:
            raise ValueError("the scan's FA map is missing")
        cluster_scan(out, fa, min_length=a.min_length)
    except (OSError, KeyError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"written: {out / 'FIBRE_CLUSTERS'}")
    return 0

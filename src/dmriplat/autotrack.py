"""Atlas-guided automatic bundle tracking, after DSI Studio's AutoTrack (Yeh et al.).

Written from the published descriptions (no DSI Studio code used; its licence does not
allow reuse): Yeh FC et al., "Population-averaged atlas of the macroscale human structural
connectome and its network topology", NeuroImage 178:57-68 (2018) — the tractography atlas
and recognition of bundles by distance to atlas trajectories; Yeh FC et al., "Automatic
removal of false connections in diffusion MRI tractography using topology-informed pruning
(TIP)", Neurotherapeutics 16:52-58 (2019); and AutoTrack's documented parameters (bundle
recognition tolerance 22, 26, 30 mm; track-to-voxel ratio 2; early stop on low yield;
randomised tracking parameters).

For each requested bundle:
1. The subject is registered to the atlas's QA template (affine, then demons), and the
   atlas bundle's streamlines are mapped into subject space.
2. Seeds are drawn in the voxels the mapped atlas bundle passes through (dilated by one
   voxel). Tracking (dmriplat.tracking, Yeh 2013 scheme, on GQI or CSD peaks) runs in
   batches, each with randomly drawn threshold (0.5–0.7 × Otsu), turning angle (45–75°),
   step (0.5–1.5 voxel) and smoothing (0–0.5); length limits follow the atlas bundle.
3. A streamline is recognised as the bundle when its symmetric Hausdorff distance to the
   nearest of the bundle's atlas representatives is within tolerance **and** no other atlas
   bundle is closer. Tolerances are tried in order (22 → 26 → 30 mm): the smallest one that
   yields the target count (track-to-voxel ratio × bundle voxels) is used.
4. Topology-informed pruning: streamlines passing through a voxel visited by no other
   streamline are removed, repeated until none remain (or ``tip_iterations``).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage

from .tracking import TrackingParams, default_threshold, track

DEFAULT_TRACKS = "Fasciculus,Cingulum,Aslant,Corticos,Thalamic_R,Reticular,Optic,Fornix,Corpus"
N_POINTS = 16
N_REPS = 24
AUTOTRACK_GB_PER_WORKER = 1.5  # floor per worker
WORKER_BASE_GB = 2.4           # fixed part per worker: 2.6 GB measured per worker on an M5 Mac (PIOP2, 0.1 GB of data)


@dataclass
class AutoTrackParams:
    tolerances: tuple = (22.0, 26.0, 30.0)
    track_voxel_ratio: float = 2.0
    yield_rate: float = 1e-5
    batch_seeds: int = 4000
    max_seeds_factor: float = 200.0      # max seeds = factor × target count
    otsu_range: tuple = (0.5, 0.7)
    angle_range: tuple = (45.0, 75.0)
    step_range: tuple = (0.5, 1.5)
    smoothing_range: tuple = (0.0, 0.5)
    tip_iterations: int = 16
    seed: int = 0
    max_seconds: float = 300.0           # per bundle: stop seeding after this and keep what was found
    min_batches: int = 10                # batches tried before a low yield ends a bundle
    share: dict | None = None            # name → names it does not compete with (overlapping bundles)


@dataclass
class BundleResult:
    name: str
    streamlines: list
    tolerance: float | None
    stats: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------- geometry
def resample(s: np.ndarray, n: int = N_POINTS) -> np.ndarray:
    s = np.asarray(s, float)
    if len(s) < 2:
        return np.repeat(s[:1], n, 0)
    seg = np.linalg.norm(np.diff(s, axis=0), axis=1)
    t = np.r_[0, np.cumsum(seg)]
    if t[-1] == 0:
        return np.repeat(s[:1], n, 0)
    q = np.linspace(0, t[-1], n)
    return np.stack([np.interp(q, t, s[:, i]) for i in range(3)], 1)


def hausdorff_to_set(cands: np.ndarray, reps: np.ndarray, cutoff=None, max_bytes: int = 64 << 20) -> np.ndarray:
    """Symmetric Hausdorff distance of each candidate (c,n,3) to its nearest representative
    (r,n,3): min over r of max(directed(c→r), directed(r→c)).

    ``cutoff`` (scalar or per candidate): distances at or above it are not needed exactly and come
    back as inf. Representatives whose bounding box is already that far from some candidate point
    are skipped (that distance bounds the Hausdorff distance from below), so comparing candidates
    with all 105 other atlas bundles touches only the few nearby ones. float32 and chunks of at
    most ``max_bytes``: the earlier version built a (256, 2520, 16, 16, 3) float64 array, ~4 GB per
    AutoTrack worker."""
    cands = np.asarray(cands, np.float32)
    reps = np.asarray(reps, np.float32)
    nc, n = len(cands), cands.shape[1] if len(cands) else N_POINTS
    out = np.full(nc, np.inf)
    if nc == 0 or len(reps) == 0:
        return out
    cut = np.full(nc, np.inf) if cutoff is None else np.broadcast_to(np.asarray(cutoff, float), (nc,)).copy()
    from .accel import kernels
    K = kernels()
    if K is not None:
        return np.asarray(K.hausdorff_to_set(np.ascontiguousarray(cands), np.ascontiguousarray(reps),
                                             np.ascontiguousarray(cut, np.float64)))
    lo, hi = reps.min(1), reps.max(1)                                   # (r,3) bounding boxes
    r2 = (reps ** 2).sum(-1)                                            # (r,n)
    m = reps.shape[1]
    cc = max(1, int(max_bytes // max(1, len(reps) * n * 3 * 4)))       # candidates per chunk (box test)
    for s in range(0, nc, cc):
        c = cands[s:s + cc]
        cu = cut[s:s + cc]
        if np.isfinite(cu).any():
            gap = np.maximum(np.maximum(lo[None, None] - c[:, :, None], c[:, :, None] - hi[None, None]), 0)
            lb = np.sqrt((gap ** 2).sum(-1)).max(1)                     # (c,r) lower bound
            need = lb < cu[:, None]
        else:
            need = np.ones((len(c), len(reps)), bool)
        cols = np.flatnonzero(need.any(0))
        if not len(cols):
            continue
        c2 = (c ** 2).sum(-1)                                           # (c,n)
        best = np.full(len(c), np.inf)
        rc = max(1, int(max_bytes // max(1, len(c) * n * m * 4)))       # representatives per sub-chunk
        for q in range(0, len(cols), rc):
            idx = cols[q:q + rc]
            d2 = c2[:, None, :, None] + r2[None, idx, None, :] - 2 * np.einsum("cid,rjd->crij", c, reps[idx])
            d = np.sqrt(np.maximum(d2, 0))
            h = np.maximum(d.min(3).max(2), d.min(2).max(2))            # (c, r')
            h[~need[:, idx]] = np.inf
            best = np.minimum(best, h.min(1))
        best[best >= cu] = np.inf
        out[s:s + cc] = best
    return out


def representatives(streams: list, k: int = N_REPS, seed: int = 0) -> np.ndarray:
    """k streamlines spread over the bundle (farthest-point sampling on resampled shapes)."""
    if not streams:
        return np.zeros((0, N_POINTS, 3))
    r = np.stack([resample(s) for s in streams])
    if len(r) <= k:
        return r
    rng = np.random.default_rng(seed)
    pick = [int(rng.integers(len(r)))]
    flat = r.reshape(len(r), -1)
    rev = r[:, ::-1].reshape(len(r), -1)
    dmin = np.full(len(r), np.inf)
    for _ in range(k - 1):
        last = flat[pick[-1]]
        d = np.minimum(np.linalg.norm(flat - last, axis=1), np.linalg.norm(rev - last, axis=1))
        dmin = np.minimum(dmin, d)
        pick.append(int(np.argmax(dmin)))
    return r[pick]


def voxels_of(streams: list, affine: np.ndarray, shape) -> np.ndarray:
    inv = np.linalg.inv(affine)
    m = np.zeros(shape, bool)
    for s in streams:
        v = np.rint(s @ inv[:3, :3].T + inv[:3, 3]).astype(int)
        ok = np.all((v >= 0) & (v < np.array(shape)), 1)
        m[tuple(v[ok].T)] = True
    return m


def tip_prune(streams: list, affine: np.ndarray, shape, iterations: int = 16) -> tuple[list, int]:
    """Topology-informed pruning (Yeh et al. 2019): drop streamlines through singular voxels."""
    inv = np.linalg.inv(affine)
    vox = []
    for s in streams:
        v = np.rint(s @ inv[:3, :3].T + inv[:3, 3]).astype(int)
        v = v[np.all((v >= 0) & (v < np.array(shape)), 1)]
        vox.append(np.unique(np.ravel_multi_index(v.T, shape)) if len(v) else np.zeros(0, int))
    keep = np.ones(len(streams), bool)
    removed = 0
    for _ in range(iterations):
        idx = np.flatnonzero(keep)
        if not len(idx):
            break
        counts = np.bincount(np.concatenate([vox[i] for i in idx]), minlength=int(np.prod(shape)))
        singular = [i for i in idx if np.any(counts[vox[i]] == 1)]
        if not singular:
            break
        keep[singular] = False
        removed += len(singular)
    return [s for s, k in zip(streams, keep) if k], removed


# ----------------------------------------------------------------------------- AutoTrack
def autotrack(peaks: np.ndarray, metric: np.ndarray, mask: np.ndarray, affine: np.ndarray, atlas, warp,
              tracts=None, params: AutoTrackParams | None = None, maps: dict | None = None,
              log=lambda m: None, on_result=None, skip: dict | None = None, workers: int | None = None) -> list:
    """peaks (X,Y,Z,K,3) world-frame unit vectors; metric (X,Y,Z,K); atlas: TractAtlas (MNI);
    warp: dmriplat.nonlinear.Warp mapping template (MNI) world → subject world.
    ``on_result(r)`` is called as each bundle finishes (to write it at once); ``skip``: {name:
    BundleResult} already done in an earlier, interrupted run. ``workers``: default from cores and
    free memory (``accel.workers_for``)."""
    prm = params or AutoTrackParams()
    rng = np.random.default_rng(prm.seed)
    shape = mask.shape
    ids = atlas.select(tracts if tracts is not None else DEFAULT_TRACKS)
    otsu = default_threshold(np.nan_to_num(metric)[..., 0], mask.astype(bool), 1.0)
    vox_mm = float(np.sqrt((affine[:3, :3] ** 2).sum(0)).min())
    vox_ml = float(abs(np.linalg.det(affine[:3, :3]))) / 1000

    log(f"── AutoTrack: mapping {len(atlas.names)} atlas bundles to the subject")
    reps, mapped = {}, {}
    for t in range(len(atlas.names)):
        st = atlas.tract(t)
        if not st:
            continue
        sub = [st[i] for i in rng.permutation(len(st))[:400]]
        mp = [warp.map_points(s) for s in sub]
        mapped[t] = mp
        reps[t] = representatives(mp, seed=prm.seed)
    # each bundle gets its own generator (seeded from the run seed and the bundle), so the result
    # does not depend on how many bundles run in parallel or in which order
    from .accel import n_workers, process_pool
    ctx = dict(peaks=peaks, metric=metric, mask=mask, affine=affine, mapped=mapped, reps=reps, otsu=otsu,
               prm=prm, maps=maps, names=atlas.names, shape=shape, vox_ml=vox_ml)
    from .accel import workers_for
    ids = list(ids)
    skip = skip or {}
    done = {t: skip[atlas.names[t]] for t in ids if atlas.names[t] in skip}
    todo = [t for t in ids if t not in done]
    if done:
        log(f"  {len(done)} bundles already done in an earlier run, {len(todo)} to track")
    if workers is None:
        import gc
        gc.collect()                                   # earlier steps (TractSeg…) release their memory first
        per = worker_gb(ctx)
        workers = workers_for(per)
        from .accel import available_memory_gb, n_workers, total_memory_gb
        avail, cores = available_memory_gb(), n_workers()
        why = (f"limited by {avail:.0f} GB of available memory (of {total_memory_gb():.0f} GB): close other apps "
               f"or restart the computer for more" if workers < cores else f"one per core ({cores})")
        log(f"  {workers} worker(s), about {per:.1f} GB each: {why}")
    workers = max(1, min(int(workers), max(1, len(todo))))
    t_all = time.time()
    n_skip = len(done)

    def report(r):
        k = len(done)
        if r.stats.get("error"):
            msg = r.stats["error"]
        else:
            s = r.stats
            msg = (f"{s['streamlines']} streamlines (target {s['target']}, tolerance {s['tolerance_mm']:g} mm, "
                   f"{s['removed_by_tip']} pruned, {s['seconds']} s)")
        left = len(ids) - k
        per = (time.time() - t_all) / max(k - n_skip, 1)          # wall seconds per bundle so far
        eta = f", about {per * left / 60:.0f} min left" if left and k - n_skip >= workers else ""
        log(f"  [{k}/{len(ids)}] {r.name}: {msg}{eta}")
        if on_result is not None:
            on_result(r)

    if todo:
        log(f"  tracking {len(todo)} bundles on {workers} worker{'s' if workers > 1 else ''}")
    if workers == 1:
        _AT.update(ctx)
        for t in todo:
            done[t] = _bundle(t)
            report(done[t])
    elif todo:
        from concurrent.futures import as_completed
        with process_pool(workers, _at_init, (ctx,)) as ex:
            futs = {ex.submit(_bundle, t): t for t in todo}
            for f in as_completed(futs):
                done[futs[f]] = f.result()
                report(done[futs[f]])
        p = _record_peak([done[t] for t in todo], ctx)
        if p:
            log(f"  measured peak per worker: {p:.1f} GB (used to size the workers next time)")
    return [done[t] for t in ids]


_AT = {}


def _nbytes(o) -> int:
    if isinstance(o, np.ndarray):
        return o.nbytes
    if isinstance(o, dict):
        return sum(_nbytes(v) for v in o.values())
    if isinstance(o, (list, tuple)):
        return sum(_nbytes(v) for v in o)
    return 0


def _peak_rss_gb() -> float:
    """Peak resident memory of this process (ru_maxrss: bytes on macOS, KiB on Linux)."""
    import sys
    try:
        import resource
    except ImportError:   # Windows: no resource module; psutil gives the peak working set there
        import psutil
        mi = psutil.Process().memory_info()
        return getattr(mi, "peak_wset", mi.rss) / 1e9
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e9 if sys.platform == "darwin" else r * 1024 / 1e9


def _calibration_file():
    import os
    from pathlib import Path
    base = Path(os.environ["DMRIPLAT_STATE_DIR"]) if os.environ.get("DMRIPLAT_STATE_DIR") else Path.home() / ".dmriplat"
    return base / "autotrack_worker_gb.json"


def worker_gb(ctx: dict) -> float:
    """Memory one worker process needs: the interpreter and libraries, its own copy of the
    shared data (each spawned worker unpickles a full copy), and working memory for one
    bundle's candidate streamlines — or, when larger, the peak measured per worker in an earlier
    run on this computer with data of similar size (within ×2), +10%. Never below
    AUTOTRACK_GB_PER_WORKER."""
    import json
    data = _nbytes(ctx) / 1e9
    # fixed part: a worker peaked at 2.6 GB on an Apple M5 with 0.1 GB of shared data (1.7 GB here
    # on Linux): interpreter, NumPy/SciPy, one bundle's candidates and distance chunks. The earlier
    # 0.35 GB guess (0.9 GB in total) let a first run on a 32 GB Mac start 10 workers and drop free
    # memory to 109 MB
    est = WORKER_BASE_GB + 1.3 * data
    try:
        cal = json.loads(_calibration_file().read_text(encoding="utf-8"))
        if 0.5 <= data / max(cal["data_gb"], 1e-9) <= 2.0:
            est = max(est, 1.1 * cal["peak_gb"])
    except Exception:
        pass
    return max(AUTOTRACK_GB_PER_WORKER, est)


def _record_peak(results, ctx) -> float | None:
    """Remember the largest per-worker peak of this run for the next estimate."""
    import json
    peaks = [r.stats.get("worker_peak_gb") for r in results if r.stats.get("worker_peak_gb")]
    if not peaks:
        return None
    p = max(peaks)
    try:
        f = _calibration_file()
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"peak_gb": p, "data_gb": _nbytes(ctx) / 1e9}), encoding="utf-8")
    except OSError:
        pass
    return p


def _at_init(ctx):
    _AT.update(ctx)


def _bundle(t):
    """Track, recognise and prune one atlas bundle (runs in a worker process)."""
    c = _AT
    peaks, metric, mask, affine, prm = c["peaks"], c["metric"], c["mask"], c["affine"], c["prm"]
    mapped, reps, otsu, shape, vox_ml, maps = c["mapped"], c["reps"], c["otsu"], c["shape"], c["vox_ml"], c["maps"]
    name = c["names"][t]
    rng = np.random.default_rng([prm.seed, t])
    if t not in mapped:
        return BundleResult(name, [], None, {"error": "bundle empty in atlas"})
    t0 = time.time()
    region = ndimage.binary_dilation(voxels_of(mapped[t], affine, shape)) & mask.astype(bool)
    if region.sum() == 0:
        return BundleResult(name, [], None, {"error": "atlas bundle maps outside the mask"})
    target = int(prm.track_voxel_ratio * region.sum())
    lengths = [np.linalg.norm(np.diff(s, axis=0), axis=1).sum() for s in mapped[t]]
    lmin, lmax = 0.5 * float(np.median(lengths)), 1.5 * float(np.max(lengths))
    shared = set((prm.share or {}).get(name, ()))
    rivals = [o for o in reps if o != t and c["names"][o] not in shared]
    others = np.concatenate([reps[o] for o in rivals]) if rivals else np.zeros((0, N_POINTS, 3))
    tol_max = max(prm.tolerances)
    acc, acc_h = [], []
    seeds = 0
    timed_out = False
    max_seeds = int(prm.max_seeds_factor * target)
    while seeds < max_seeds:
        tp = TrackingParams(threshold=otsu * rng.uniform(*prm.otsu_range), angle_deg=rng.uniform(*prm.angle_range),
                            step_vox=rng.uniform(*prm.step_range), smoothing=rng.uniform(*prm.smoothing_range),
                            min_length_mm=lmin, max_length_mm=lmax, n_tracts=prm.batch_seeds,
                            max_seeds=prm.batch_seeds, batch=prm.batch_seeds,
                            seed=int(rng.integers(1 << 31)))
        res = track(peaks, metric, mask, affine, tp, seed_mask=region, workers=1)
        seeds += prm.batch_seeds
        if res.streamlines:
            cand = np.stack([resample(s) for s in res.streamlines])
            h = hausdorff_to_set(cand, reps[t], cutoff=tol_max + 1e-6)
            ok = np.flatnonzero(h <= tol_max)
            if len(ok) and len(others):
                # only whether another bundle is closer matters: cut off at this bundle's distance
                ho = hausdorff_to_set(cand[ok], others, cutoff=h[ok] + 1e-6)
                ok = ok[h[ok] <= ho]
            acc += [res.streamlines[i] for i in ok]
            acc_h += list(h[ok])
        n_best = int(np.sum(np.array(acc_h) <= prm.tolerances[0]))
        if n_best >= target:
            break
        if seeds >= prm.min_batches * prm.batch_seeds and len(acc) / seeds < prm.yield_rate:
            break
        if time.time() - t0 > prm.max_seconds:
            timed_out = True
            break
    acc_h = np.array(acc_h)
    tol = None
    for tl in prm.tolerances:
        if np.sum(acc_h <= tl) >= target:
            tol = tl
            break
    tol_used = tol if tol is not None else tol_max
    chosen = [s for s, hh in zip(acc, acc_h) if hh <= tol_used]
    pruned, n_removed = tip_prune(chosen, affine, shape, prm.tip_iterations)
    stats = {"streamlines": len(pruned), "target": target, "seeds": seeds,
             "tolerance_mm": tol_used, "target_reached": tol is not None,
             "removed_by_tip": n_removed, "seconds": round(time.time() - t0, 1), "time_limit_reached": timed_out}
    if pruned:
        L = np.array([np.linalg.norm(np.diff(s, axis=0), axis=1).sum() for s in pruned])
        vol = voxels_of(pruned, affine, shape)
        stats.update({"mean_length_mm": round(float(L.mean()), 1), "volume_ml": round(float(vol.sum() * vox_ml), 2)})
        for k, img in (maps or {}).items():
            stats[f"mean_{k}"] = float(np.mean(img[vol]))
    stats["worker_peak_gb"] = round(_peak_rss_gb(), 2)
    return BundleResult(name, pruned, tol_used, stats)


# ----------------------------------------------------------------------------- workflow
SCALE_STARTS = (0.74, 0.82, 0.90, 1.0)  # isotropic template → subject sizes tried (det 0.4–1.0)


def subject_to_template(qa: np.ndarray, qa_affine: np.ndarray, template: np.ndarray, template_affine: np.ndarray,
                        spacing: float = 2.0, log=lambda m: None, staged: bool = False, init_matrix=None):
    """Affine (12 dof, NMI) + demons: template world → subject world.

    ``staged``: rigid → 9 dof → 12 dof, each starting from the previous, with samples outside
    the subject's field of view ignored (robust to cropped T1 fields of view). ``init_matrix``:
    an affine from an earlier pass (template world → subject world); with Greedy, the refined
    result is kept only if it matches the template better than this start."""
    from .nonlinear import register_nonlinear
    from .register import DEFAULT_LEVELS, nmi, register
    zoom = np.abs(np.diag(template_affine)[:3]) / spacing
    tpl = ndimage.zoom(np.asarray(template, float), zoom, order=1)
    taff = template_affine.copy()
    taff[:3, :3] = template_affine[:3, :3] / zoom
    taff[:3, 3] = template_affine[:3, 3] + template_affine[:3, :3] @ ((1 / zoom - 1) / 2)
    tmask = tpl > np.percentile(tpl[tpl > 0], 5) if (tpl > 0).any() else tpl > 0
    from . import greedy_backend as gb
    reg, backend = None, "native"

    def aff_cc(M):
        co = (np.linalg.inv(qa_affine) @ M @ taff @ np.vstack([np.indices(tpl.shape).reshape(3, -1), np.ones(tpl.size)]))[:3]
        lin = ndimage.map_coordinates(np.asarray(qa, float), co, order=1).reshape(tpl.shape)
        return float(np.corrcoef(lin[tmask], tpl[tmask])[0, 1])
    if staged and gb.available():               # validated on T1 → MNI; the QA → QA-template path keeps its own code
        try:
            t_g = time.time()
            M = gb.linear(tpl, taff, qa, qa_affine, dof=12, metric="NMI", init=init_matrix,
                          iterations="100x50x10" if init_matrix is None else "50x20")
            if init_matrix is not None and aff_cc(np.asarray(init_matrix)) >= aff_cc(M):
                M = np.asarray(init_matrix)          # the earlier pass fits at least as well
            if gb.plausible(M):
                from types import SimpleNamespace
                reg, backend = SimpleNamespace(matrix=M), "greedy"
                log(f"  affine registration to the template (12 dof, NMI, Greedy): {time.time() - t_g:.1f} s")
            else:
                log("  Greedy's affine result was implausible; using dmriplat's own registration")
        except Exception as exc:  # fall back to the built-in registration
            log(f"  Greedy unavailable ({exc}); using dmriplat's own registration")
    if reg is not None:
        pass
    elif staged:
        log("  affine registration to the template (rigid, scale search, 9 → 12 dof, NMI)")
        kw = dict(fixed_mask=tmask, metric=nmi, ignore_outside=True)
        rig = register(tpl, taff, qa, qa_affine, dof=6, levels=DEFAULT_LEVELS[:1], **kw)
        # Powell started at the template's own size can stall at scale ≈ 1 (seen for every T1
        # tested at the coarse level; ds001226 PAT01 never left it: brain mask on the scalp),
        # so the coarse 9-dof fit is started from several sizes and the best kept.
        starts = []
        for s in SCALE_STARTS:
            r = register(tpl, taff, qa, qa_affine, dof=9, init=np.r_[rig.params, [100 * np.log(s)] * 3],
                         levels=DEFAULT_LEVELS[:1], **kw)
            starts.append((r.history[-1]["similarity"], s, r))
        best = max(starts, key=lambda t: t[0])
        log("  scale search: " + ", ".join(f"start {s:.2f} → NMI {v:.4f}" for v, s, _ in starts))
        reg = register(tpl, taff, qa, qa_affine, dof=9, init=best[2].params, levels=DEFAULT_LEVELS[1:], **kw)
        reg = register(tpl, taff, qa, qa_affine, dof=12, init=reg.params, levels=DEFAULT_LEVELS[1:], **kw)
    else:
        log("  affine registration to the QA template (12 dof, NMI)")
        reg = register(tpl, taff, qa, qa_affine, dof=12, fixed_mask=tmask, metric=nmi)
    log("  nonlinear registration (demons)")
    warp = register_nonlinear(tpl, taff, qa, qa_affine, reg.matrix, fixed_mask=tmask, log=log)
    sub_on_tpl = warp.warp_image(qa, qa_affine)
    cc = float(np.corrcoef(sub_on_tpl[tmask], tpl[tmask])[0, 1])
    lin = ndimage.map_coordinates(np.asarray(qa, float), (np.linalg.inv(qa_affine) @ reg.matrix @ taff @ np.vstack(
        [np.indices(tpl.shape).reshape(3, -1), np.ones(tpl.size)]))[:3], order=1).reshape(tpl.shape)
    cc_aff = float(np.corrcoef(lin[tmask], tpl[tmask])[0, 1])
    q = {"affine_correlation": round(cc_aff, 3), "nonlinear_correlation": round(cc, 3),
         "affine_scale_det": round(float(abs(np.linalg.det(reg.matrix[:3, :3]))), 3)}
    q["affine_backend"] = backend
    if staged and backend == "native":
        q["scale_search"] = {f"{s:.2f}": round(v, 4) for v, s, _ in starts}
    return warp, q


def _counterpart(name: str):
    for a, b in (("_L", "_R"), ("_R", "_L"), ("_left", "_right"), ("_right", "_left")):
        if name.endswith(a):
            return name[: -len(a)] + b
    return None


def flag_bundles(results, min_streamlines: int = 50, min_fraction: float = 0.1,
                 min_side_ratio: float = 0.2, low_fraction: float = 0.2) -> dict:
    """Bundles to treat with care: name → reasons. A bundle is flagged when it has fewer than
    ``min_streamlines`` streamlines or less than ``min_fraction`` of its target, or fewer than
    ``min_side_ratio`` × its other-hemisphere counterpart (PIOP2 sub-0001: MLF_L 37 streamlines,
    a near-empty bundle that nothing reported). ``low_bundles`` gives a softer note."""
    n = {r.name: int(r.stats.get("streamlines", 0)) for r in results if not r.stats.get("error")}
    out = {}
    for r in results:
        s, why = r.stats, []
        if s.get("error"):
            out[r.name] = ["failed: " + str(s["error"])[:80]]
            continue
        k, target = n[r.name], int(s.get("target") or 0)
        if k < min_streamlines or (target and k < min_fraction * target):
            why.append(f"only {k} streamlines" + (f" (target {target})" if target else ""))
        o = _counterpart(r.name)
        if o in n and n[o] > 0 and k < min_side_ratio * n[o]:
            why.append(f"{k} vs {n[o]} in {o}")
        if why:
            out[r.name] = why
    return out


def low_bundles(results, low_fraction: float = 0.2, flagged: dict | None = None) -> dict:
    """Bundles not flagged but under ``low_fraction`` of their target: name → note (0.16.1,
    PIOP2: MLF_L 518 of 4,802, 11%). Usable, but profiles along them are noisier."""
    out = {}
    for r in results:
        s = r.stats
        if s.get("error") or (flagged and r.name in flagged):
            continue
        k, target = int(s.get("streamlines", 0)), int(s.get("target") or 0)
        if target and k < low_fraction * target:
            out[r.name] = f"{k} streamlines, {100 * k / target:.0f}% of target"
    return out


def run_autotrack(peaks_path, qa_path, out_dir, *, atlas_path, template_path, tracts=None, mask_path=None,
                  params: AutoTrackParams | None = None, maps: dict | None = None, log=print,
                  workers: int | None = None, restart: bool = False) -> dict:
    """Each bundle is written (``<name>.tck`` and a line in ``autotrack_progress.json``) as soon
    as it is finished, so a stopped run keeps its finished bundles; running the same command
    again resumes (``restart=True`` starts over)."""
    import nibabel as nib

    from .atlas_io import read_tt
    from .tracking import save_streamlines
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pk_img = nib.load(str(peaks_path))
    pk = np.asarray(pk_img.dataobj, np.float32)
    vec = pk.reshape(pk.shape[:3] + (-1, 3))
    metric = np.linalg.norm(np.nan_to_num(vec), axis=-1)
    mask = (np.asarray(nib.load(str(mask_path)).dataobj) > 0) if mask_path else metric[..., 0] > 0
    qa_img = nib.load(str(qa_path))
    qa = np.asarray(qa_img.dataobj, np.float32)
    qa = qa[..., 0] if qa.ndim == 4 else qa
    tpl_img = nib.load(str(template_path))
    atlas = read_tt(atlas_path)
    warp, reg_q = subject_to_template(qa, qa_img.affine, np.asarray(tpl_img.dataobj, np.float32), tpl_img.affine, log=log)
    loaded = {k: np.asarray(nib.load(str(v)).dataobj, np.float32) for k, v in (maps or {}).items()}
    loaded = {k: (v[..., 0] if v.ndim == 4 else v) for k, v in loaded.items()}
    from dataclasses import asdict
    from .tracking import load_streamlines
    prm = params or AutoTrackParams()
    key = {"peaks": str(Path(peaks_path).resolve()), "peaks_mtime": Path(peaks_path).stat().st_mtime,
           "atlas": str(atlas_path), "params": json.loads(json.dumps(asdict(prm))), "maps": sorted(loaded)}
    prog_path = out / "autotrack_progress.json"
    skip = {}
    if prog_path.exists() and not restart:
        try:
            prog = json.loads(prog_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            prog = {}
        if prog.get("key") == key:
            for name, s in prog.get("bundles", {}).items():
                f = out / f"{name}.tck"
                sl = load_streamlines(f) if f.exists() else []
                if s.get("error") or len(sl) == s.get("streamlines", 0):
                    skip[name] = BundleResult(name, sl, s.get("tolerance_mm"), s)
        else:
            log("  earlier AutoTrack output in this folder used other inputs or settings: starting over")
    progress = {"key": key, "bundles": {n: r.stats for n, r in skip.items()}}

    def write(r):
        if r.streamlines:
            save_streamlines(r.streamlines, out / f"{r.name}.tck")
        progress["bundles"][r.name] = r.stats
        tmp = prog_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(progress, indent=1) + "\n", encoding="utf-8")
        tmp.replace(prog_path)

    res = autotrack(vec, metric, mask, pk_img.affine, atlas, warp, tracts, prm, loaded, log,
                    on_result=write, skip=skip, workers=workers)
    flags = flag_bundles(res)
    for r in res:
        r.stats["flags"] = flags.get(r.name, [])
    if flags:
        log(f"[WARNING] {len(flags)} AutoTrack bundle(s) look unreliable (check before using them): "
            + "; ".join(f"{b}: {', '.join(f)}" for b, f in flags.items()))
    low = low_bundles(res, flagged=flags)
    if low:
        log(f"  note: {len(low)} bundle(s) usable but sparse (under 20% of target; noisier profiles): "
            + "; ".join(f"{b}: {v}" for b, v in low.items()))
    summary = {"registration": reg_q, "peaks": str(peaks_path), "atlas": str(atlas_path), "bundles": {},
               "flagged": flags, "low": low}
    for r in res:
        summary["bundles"][r.name] = r.stats
    (out / "autotrack.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    rows = ["bundle\t" + "\t".join(["streamlines", "tolerance_mm", "mean_length_mm", "volume_ml"] +
                                   [f"mean_{k}" for k in loaded] + ["flag"])]
    for r in res:
        s = r.stats
        rows.append("\t".join([r.name] + [str(s.get(k, "")) for k in
                                          ["streamlines", "tolerance_mm", "mean_length_mm", "volume_ml"] +
                                          [f"mean_{k}" for k in loaded]] + ["; ".join(s.get("flags", []))]))
    (out / "autotrack_stats.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return {"summary": summary, "results": res, "warp": warp}


def main(argv=None) -> int:
    import argparse
    import sys
    p = argparse.ArgumentParser(
        prog="dmri-autotrack",
        description="Automatic bundle tracking guided by a population tractography atlas (after DSI Studio's "
                    "AutoTrack), on GQI or CSD peaks. Needs: dmri-models install autotrack --atlas human.tt.gz")
    p.add_argument("peaks", help="*_gqi_peaks.nii.gz or *_peaks.nii.gz (dmri-fod)")
    p.add_argument("--qa", required=True, help="image for registration to the QA template: GQI *_gqi_qa.nii.gz "
                                               "(best), or FA")
    p.add_argument("-o", "--out", required=True)
    p.add_argument("--tracts", default=DEFAULT_TRACKS, help="comma list of (partial) bundle names; 'all' for every bundle")
    p.add_argument("--mask")
    p.add_argument("--tolerance", default="22,26,30")
    p.add_argument("--track-voxel-ratio", type=float, default=2.0)
    p.add_argument("--map", action="append", default=[], metavar="NAME=FILE",
                   help="scalar map to average inside each bundle (repeatable), e.g. FA=sub_FA.nii.gz")
    p.add_argument("--models-dir")
    p.add_argument("--workers", type=int, help="bundles tracked at the same time (default: from cores and free "
                                                "memory, ~0.8 GB each)")
    p.add_argument("--max-seconds", type=float, default=300.0, help="time limit per bundle (default 300 s)")
    p.add_argument("--restart", action="store_true", help="ignore bundles finished by an earlier, stopped run")
    a = p.parse_args(argv)
    from .autotrack_models import model_paths
    try:
        mp = model_paths(Path(a.models_dir) if a.models_dir else None)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    prm = AutoTrackParams(tolerances=tuple(float(x) for x in a.tolerance.split(",")),
                          track_voxel_ratio=a.track_voxel_ratio, max_seconds=a.max_seconds)
    maps = dict(m.split("=", 1) for m in a.map)
    r = run_autotrack(a.peaks, a.qa, a.out, atlas_path=mp["atlas"], template_path=mp["template"],
                      tracts="" if a.tracts == "all" else a.tracts, mask_path=a.mask, params=prm, maps=maps,
                      log=lambda m: print(m, file=sys.stderr), workers=a.workers, restart=a.restart)
    print(json.dumps(r["summary"]["registration"]))
    print((Path(a.out) / "autotrack_stats.tsv").read_text(encoding="utf-8"))
    return 0

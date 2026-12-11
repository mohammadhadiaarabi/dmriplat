"""Deterministic fibre tracking on peaks, after Yeh et al. 2013 (QA-guided tracking).

Yeh FC, Verstynen TD, Wang Y, Fernández-Miranda JC, Tseng WYI. "Deterministic diffusion fiber
tracking improved by quantitative anisotropy." PLoS One 8:e80713 (2013). Written from the
paper; no DSI Studio code used.

At each step, each of the 8 voxels around the current point offers the one fibre (of its up
to K peaks) closest in angle to the incoming direction, if that fibre's metric (QA for GQI,
FOD amplitude for CSD) exceeds the threshold and its angle is within the turning limit.
The offered directions — sign-aligned with the incoming direction — are averaged with
trilinear weights; the same weights interpolate the metric, and tracking stops when it
drops below the threshold, when no voxel offers a direction, or outside the mask. With
``smoothing`` s the new direction is (1 − s)·new + s·previous. Steps use the midpoint rule
(``integrator="rk2"``, direction re-evaluated half a step ahead) by default; ``"euler"``
uses one direction per step as described in the paper. On a circular test field Euler
drifted outward by ~1 mm per 200 mm of path; the midpoint rule removes most of that. Seeds are random points in
the seed mask; each seed is tracked both ways from its strongest fibre and the halves
joined. Streamlines shorter than ``min_length`` or longer than ``max_length`` are dropped.

Everything is vectorised over a batch of streamlines. Peak vectors are in the world (RAS+)
frame; positions are advanced in voxel coordinates through the inverse of the affine's
linear part, so oblique and anisotropic grids are handled exactly. Output streamlines are
in world millimetres (``.tck`` as MRtrix3, ``.trk`` as TrackVis, via nibabel).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .gradcheck import otsu_threshold

_CORNERS = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])


@dataclass
class TrackingParams:
    threshold: float | None = None       # metric threshold; None → 0.6 × Otsu (Yeh's default rule)
    otsu_scale: float = 0.6
    angle_deg: float = 60.0
    step_vox: float = 0.5                # step size in units of the smallest voxel size
    smoothing: float = 0.0
    integrator: str = "rk2"              # "euler" = one direction per step, as in Yeh 2013
    min_length_mm: float = 30.0
    max_length_mm: float = 300.0
    n_tracts: int = 20000
    max_seeds: int | None = None         # default 50 × n_tracts
    batch: int = 5000                    # seeds per batch; batches run in parallel processes
    seed: int = 0


@dataclass
class TrackingResult:
    streamlines: list                    # each (n_points, 3) world mm
    params: TrackingParams
    threshold: float
    seeds_tried: int
    stats: dict = field(default_factory=dict)


def default_threshold(metric_first: np.ndarray, mask: np.ndarray, scale: float = 0.6) -> float:
    v = metric_first[mask & (metric_first > 0)]
    return float(scale * otsu_threshold(v)) if v.size else 0.0


class PeakField:
    def __init__(self, peaks: np.ndarray, metric: np.ndarray, mask: np.ndarray, affine: np.ndarray):
        """peaks (X,Y,Z,K,3) world unit vectors (NaN = none); metric (X,Y,Z,K)."""
        self.shape = np.array(mask.shape)
        u = np.nan_to_num(np.asarray(peaks, np.float32))
        nrm = np.linalg.norm(u, axis=-1, keepdims=True)
        self.u = np.where(nrm > 0, u / np.maximum(nrm, 1e-12), 0).reshape(-1, u.shape[-2], 3)
        met = np.nan_to_num(np.asarray(metric, np.float32))
        met[nrm[..., 0] == 0] = 0
        self.m = met.reshape(-1, met.shape[-1])
        self.mask = mask.astype(bool).reshape(-1)
        self.affine = np.asarray(affine, float)
        self.lin_inv = np.linalg.inv(self.affine[:3, :3])

    def _flat(self, ijk):
        return (ijk[..., 0] * self.shape[1] + ijk[..., 1]) * self.shape[2] + ijk[..., 2]

    def direction(self, p, v_prev, thr, cos_max):
        """p (n,3) voxel coords, v_prev (n,3) world unit. Returns new dir (n,3), metric (n,), ok (n,)."""
        base = np.floor(p).astype(int)
        frac = p - base
        idx = base[:, None, :] + _CORNERS[None]                          # (n,8,3)
        inside = np.all((idx >= 0) & (idx < self.shape), -1)
        w = np.prod(np.where(_CORNERS[None], frac[:, None], 1 - frac[:, None]), -1) * inside
        flat = self._flat(np.clip(idx, 0, self.shape - 1))
        u = self.u[flat]                                                 # (n,8,K,3)
        met = self.m[flat]                                               # (n,8,K)
        dots = np.einsum("nckd,nd->nck", u, v_prev)
        valid = (met > thr) & (np.abs(dots) >= cos_max)
        score = np.where(valid, np.abs(dots), -1.0)
        k = score.argmax(-1)                                             # (n,8)
        good = np.take_along_axis(valid, k[..., None], -1)[..., 0] & (w > 0)
        uc = np.take_along_axis(u, k[..., None, None], 2)[:, :, 0]       # (n,8,3)
        sign = np.sign(np.take_along_axis(dots, k[..., None], -1)[..., 0])
        wg = w * good
        d = np.einsum("nc,nc,ncd->nd", wg, sign, uc)
        mval = np.einsum("nc,nc->n", wg, np.take_along_axis(met, k[..., None], -1)[..., 0])
        nd = np.linalg.norm(d, axis=1)
        ok = (nd > 1e-9) & (mval > thr)
        return d / np.maximum(nd, 1e-12)[:, None], mval, ok

    def in_mask(self, p):
        ijk = np.rint(p).astype(int)
        inside = np.all((ijk >= 0) & (ijk < self.shape), -1)
        out = np.zeros(len(p), bool)
        out[inside] = self.mask[self._flat(ijk[inside])]
        return out

    def to_world(self, p):
        return p @ self.affine[:3, :3].T + self.affine[:3, 3]


def _track_half(field: PeakField, p0, v0, prm: TrackingParams, thr, step_mm, max_steps):
    n = len(p0)
    pts = np.full((max_steps + 1, n, 3), np.nan, np.float32)
    pts[0] = p0
    p, v = p0.copy(), v0.copy()
    alive = np.ones(n, bool)
    cos_max = np.cos(np.radians(prm.angle_deg))
    for s in range(1, max_steps + 1):
        a = np.flatnonzero(alive)
        if not len(a):
            break
        d, _, ok = field.direction(p[a], v[a], thr, cos_max)
        if prm.integrator == "rk2":  # midpoint rule: direction re-evaluated half a step ahead
            mid = p[a] + (0.5 * step_mm * d) @ field.lin_inv.T
            d2, _, ok2 = field.direction(mid, d, thr, cos_max)
            d = np.where(ok2[:, None], d2, d)
        if prm.smoothing > 0:
            d = (1 - prm.smoothing) * d + prm.smoothing * v[a]
            d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
        newp = p[a] + (step_mm * d) @ field.lin_inv.T
        ok &= field.in_mask(newp)
        alive[a[~ok]] = False
        a, d, newp = a[ok], d[ok], newp[ok]
        p[a], v[a] = newp, d
        pts[s, a] = newp
    return pts


def _seed_lines_rust(K, field: PeakField, prm: TrackingParams, thr, step_mm, max_steps, p0):
    """The same as _seed_lines, by the compiled kernel (threads over seeds)."""
    if not hasattr(field, "_mask_u8"):
        field._mask_u8 = np.ascontiguousarray(field.mask, np.uint8)
        field._u32 = np.ascontiguousarray(field.u, np.float32)
        field._m32 = np.ascontiguousarray(field.m, np.float32)
    flat, offs = K.track_seeds(field._u32, field._m32, field._mask_u8, [int(x) for x in field.shape],
                               np.ascontiguousarray(field.lin_inv, np.float64), np.ascontiguousarray(p0, np.float64),
                               float(np.float32(thr)), float(np.cos(np.radians(prm.angle_deg))), float(step_mm),
                               int(max_steps), prm.integrator == "rk2", float(prm.smoothing))
    pts = flat.reshape(-1, 3)
    out = []
    for i in range(len(offs) - 1):
        n = offs[i + 1] - offs[i]
        if n == 0:
            continue                                   # no fibre above threshold at the seed
        length = (n - 1) * step_mm
        if length < prm.min_length_mm:
            out.append(("short", None))
        elif length > prm.max_length_mm:
            out.append(("long", None))
        else:
            out.append(("ok", field.to_world(pts[offs[i]:offs[i + 1]].astype(float)).astype(np.float32)))
    return out


def _seed_lines(field: PeakField, prm: TrackingParams, thr, step_mm, max_steps, p0):
    """Track one batch of seed points both ways → list of (status, world line) in seed order;
    status is "ok", "short" or "long". Seeds without a fibre above threshold are dropped."""
    from .accel import kernels
    K = kernels()
    if K is not None:
        return _seed_lines_rust(K, field, prm, thr, step_mm, max_steps, p0)
    ijk = np.clip(np.rint(p0).astype(int), 0, field.shape - 1)
    flat = field._flat(ijk)
    k = field.m[flat].argmax(1)
    v0 = field.u[flat, k]
    good = (field.m[flat, k] > thr) & (np.linalg.norm(v0, axis=1) > 0)
    p0, v0 = p0[good], v0[good]
    if not len(p0):
        return []
    fwd = _track_half(field, p0, v0, prm, thr, step_mm, max_steps)
    bwd = _track_half(field, p0, -v0, prm, thr, step_mm, max_steps)
    out = []
    for i in range(len(p0)):
        f = fwd[:, i][~np.isnan(fwd[:, i, 0])]
        b = bwd[1:, i][~np.isnan(bwd[1:, i, 0])][::-1]
        line = np.vstack([b, f])
        length = (len(line) - 1) * step_mm
        if length < prm.min_length_mm:
            out.append(("short", None))
        elif length > prm.max_length_mm:
            out.append(("long", None))
        else:
            out.append(("ok", field.to_world(line.astype(float)).astype(np.float32)))
    return out


_W = {}


def _worker_init(field, prm, thr, step_mm, max_steps):
    _W.update(field=field, prm=prm, thr=thr, step_mm=step_mm, max_steps=max_steps)


def _worker_batch(p0):
    return _seed_lines(_W["field"], _W["prm"], _W["thr"], _W["step_mm"], _W["max_steps"], p0)


def track(peaks, metric, mask, affine, params: TrackingParams | None = None, seed_mask=None,
          log=lambda m: None, workers: int | None = None) -> TrackingResult:
    """Deterministic peak tracking. Seed batches are drawn in order from one generator and their
    results accepted in that order, so the streamlines are identical for any number of
    ``workers`` (default: ``accel.n_workers()``; batches are tracked in parallel processes)."""
    prm = params or TrackingParams()
    field = PeakField(peaks, metric, mask, affine)
    thr = prm.threshold if prm.threshold is not None else default_threshold(
        np.nan_to_num(np.asarray(metric))[..., 0], mask.astype(bool), prm.otsu_scale)
    vox = np.sqrt((np.asarray(affine)[:3, :3] ** 2).sum(0))
    step_mm = prm.step_vox * float(vox.min())
    max_steps = int(np.ceil(prm.max_length_mm / step_mm)) + 1
    rng = np.random.default_rng(prm.seed)
    sm = (seed_mask if seed_mask is not None else mask).astype(bool)
    seed_vox = np.argwhere(sm)
    max_seeds = prm.max_seeds or 50 * prm.n_tracts
    if workers is None:
        from .accel import n_workers
        workers = n_workers()
    n_batches = -(-max_seeds // prm.batch)
    workers = max(1, min(int(workers), n_batches))
    from .accel import kernels
    if kernels() is not None:
        workers = 1                          # the compiled kernel uses threads over seeds itself
    drawn = [0]

    def next_batch():                       # same draws, same order, whatever the worker count
        if drawn[0] >= max_seeds:
            return None
        nb = min(prm.batch, max_seeds - drawn[0])
        drawn[0] += nb
        return seed_vox[rng.integers(len(seed_vox), size=nb)] + rng.uniform(-0.5, 0.5, (nb, 3))

    kept, tried, too_short, too_long = [], 0, 0, 0

    def accept(p0_len, lines):
        nonlocal tried, too_short, too_long
        tried += p0_len
        for status, line in lines:
            if status == "short":
                too_short += 1
            elif status == "long":
                too_long += 1
            else:
                kept.append(line)
                if len(kept) >= prm.n_tracts:
                    break
        log(f"  {len(kept)} / {prm.n_tracts} streamlines from {tried} seeds")

    if workers == 1:
        while len(kept) < prm.n_tracts:
            p0 = next_batch()
            if p0 is None:
                break
            accept(len(p0), _seed_lines(field, prm, thr, step_mm, max_steps, p0))
    else:
        from collections import deque
        from .accel import process_pool
        with process_pool(workers, _worker_init, (field, prm, thr, step_mm, max_steps)) as ex:
            pending = deque()
            while True:
                while len(pending) < 2 * workers:
                    p0 = next_batch()
                    if p0 is None:
                        break
                    pending.append((len(p0), ex.submit(_worker_batch, p0)))
                if not pending or len(kept) >= prm.n_tracts:
                    break
                n0, fut = pending.popleft()
                accept(n0, fut.result())
                if len(kept) >= prm.n_tracts:
                    break
            for _, fut in pending:
                fut.cancel()
    lengths = np.array([(len(s) - 1) * step_mm for s in kept]) if kept else np.zeros(0)
    stats = {"streamlines": len(kept), "seeds_tried": tried, "rejected_short": too_short,
             "rejected_long": too_long, "threshold": thr, "step_mm": step_mm,
             "mean_length_mm": float(lengths.mean()) if len(lengths) else 0.0,
             "median_length_mm": float(np.median(lengths)) if len(lengths) else 0.0}
    return TrackingResult(streamlines=kept, params=prm, threshold=thr, seeds_tried=tried, stats=stats)


def save_streamlines(streamlines, path, reference_img=None) -> None:
    """Write .tck (MRtrix3) or .trk (TrackVis; needs the reference image) in world mm."""
    import nibabel as nib
    from nibabel.streamlines import Tractogram
    t = Tractogram(streamlines, affine_to_rasmm=np.eye(4))
    path = str(path)
    if path.endswith(".trk"):
        if reference_img is None:
            raise ValueError(".trk needs a reference image")
        hdr = {"voxel_to_rasmm": reference_img.affine, "dimensions": reference_img.shape[:3],
               "voxel_sizes": reference_img.header.get_zooms()[:3], "voxel_order": "".join(
                   nib.aff2axcodes(reference_img.affine))}
        nib.streamlines.save(t, path, header=hdr)
    else:
        nib.streamlines.save(t, path)


def load_streamlines(path) -> list:
    import nibabel as nib
    return list(nib.streamlines.load(str(path)).streamlines)

"""FOD intensity normalisation, a tissue map for anatomical constraints, and probabilistic
FOD tractography with anatomically-constrained termination — the tracking stage of a
micapipe-style structural connectome, written from the papers:

* Normalisation (after Raffelt et al., ISMRM 2017, and Dhollander et al., NeuroImage 2021,
  MRtrix ``mtnormalise``): in a multi-tissue fit the tissue fractions should sum to 1; their
  sum is modelled as a smooth multiplicative field (3rd-order polynomial in log space, fitted
  robustly inside the brain) that is divided out of every tissue. FOD amplitudes then have
  MRtrix's scale, so micapipe's cutoff (0.06) means the same thing.
* Tissue map ("5TT-like"): cortical GM, subcortical GM, WM, CSF from the normalised MSMT
  tissue fractions; subcortical GM taken from the atlas's subcortical nodes. MRtrix's ACT uses
  a T1 segmentation instead (5ttgen); this diffusion-based map is coarser (documented).
* Tracking: probabilistic FOD sampling within a cone (Tournier et al., ISMRM 2010, iFOD1
  style): at each step candidate directions within ``angle`` of the current one are drawn
  from a dense sphere and one is chosen with probability ∝ FOD amplitude (trilinearly
  interpolated SH), among those above ``cutoff``. ACT rules (Smith et al., NeuroImage 2012):
  stop and **accept** on entering cortical GM (cropped at the GM–WM interface, as
  ``-crop_at_gmwmi``) or when the FOD vanishes inside subcortical GM; **reject** on entering
  CSF, on leaving the brain except through its inferior boundary (brainstem), or when the
  FOD vanishes in WM. Seeds on the GM–WM interface. micapipe's settings by default: step
  0.5 mm, angle 22.5° per step, cutoff 0.06, length 10–400 mm.
"""

from __future__ import annotations

from .accel import gpu_fallback
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .models.sh import fibonacci_hemisphere, lmax_from_n, sh_basis

SQRT4PI = np.sqrt(4 * np.pi)


# ----------------------------------------------------------------------------- normalisation
def _poly3(xyz):
    x, y, z = xyz.T
    terms = [np.ones_like(x)]
    for i in range(4):
        for j in range(4 - i):
            for k in range(4 - i - j):
                if i + j + k:
                    terms.append(x ** i * y ** j * z ** k)
    return np.stack(terms, 1)


def mtnormalise(wm_fod, gm, csf, mask, iterations: int = 5):
    """Return (wm_fod, gm, csf) divided by a smooth field so tissue fractions sum to ≈ 1,
    plus the field. gm/csf are l=0 coefficients (as dmri-fod writes them)."""
    m = mask.astype(bool)
    total = (wm_fod[..., 0] + gm + csf) * SQRT4PI
    idx = np.argwhere(m & (total > 0))
    c = (idx - idx.mean(0)) / (np.ptp(idx, 0) / 2 + 1e-9)
    design = _poly3(c)
    y = np.log(total[tuple(idx.T)])
    keep = np.ones(len(y), bool)
    for _ in range(iterations):
        beta, *_ = np.linalg.lstsq(design[keep], y[keep], rcond=None)
        r = y - design @ beta
        mad = 1.4826 * np.median(np.abs(r[keep] - np.median(r[keep])))
        keep = np.abs(r - np.median(r[keep])) < 3 * mad
    allidx = np.argwhere(m)
    ca = (allidx - idx.mean(0)) / (np.ptp(idx, 0) / 2 + 1e-9)
    field = np.ones(mask.shape)
    field[tuple(allidx.T)] = np.exp(_poly3(ca) @ beta)
    return wm_fod / field[..., None], gm / field, csf / field, field


def tissue_map(wm_fod, gm, csf, mask, subcortex_mask=None):
    """(X,Y,Z,4) partial volumes [cGM, sGM, WM, CSF] summing to 1 inside the mask."""
    wm = np.clip(wm_fod[..., 0] * SQRT4PI, 0, None)
    g = np.clip(gm * SQRT4PI, 0, None)
    c = np.clip(csf * SQRT4PI, 0, None)
    tot = wm + g + c
    tot[tot == 0] = 1
    wm, g, c = wm / tot, g / tot, c / tot
    s = subcortex_mask.astype(bool) if subcortex_mask is not None else np.zeros(mask.shape, bool)
    out = np.stack([np.where(s, 0, g), np.where(s, g + 0.5 * wm, 0), np.where(s, 0.5 * wm, wm), c], -1)
    out[~mask.astype(bool)] = 0
    return out


def gmwmi_mask(tissues, mask):
    """WM voxels (WM > 0.5) touching cortical GM (> 0.5) — seeds on the GM–WM interface."""
    wm = tissues[..., 2] > 0.5
    cgm = tissues[..., 0] > 0.5
    return wm & ndimage.binary_dilation(cgm) & mask.astype(bool)


# ----------------------------------------------------------------------------- tracking
@dataclass
class ProbParams:
    step_mm: float = 0.5
    angle_deg: float = 22.5
    cutoff: float = 0.06
    min_length_mm: float = 10.0
    max_length_mm: float = 400.0
    n_tracts: int = 100000
    batch: int = 20000
    gpu_batch: int = 5000                # seeds per GPU batch: bounds GPU memory (20000 used ~18 GB on Metal)
    n_sphere: int = 3000
    inferior_exit_mm: float | None = 5.0   # accept leaving the mask this close to its lowest point
    seed: int = 0


class FODField:
    def __init__(self, fod, tissues, mask, affine, n_sphere=3000, tissue_affine=None):
        """``tissues`` may be on its own grid (e.g. a 1 mm T1 5TT image placed in diffusion
        world space): give its voxel→world ``tissue_affine``; default: the FOD grid."""
        self.f = np.asarray(fod, np.float32)
        self.shape = np.array(mask.shape)
        self.t = np.asarray(tissues, np.float32)[..., :4]
        self.t_shape = np.array(self.t.shape[:3])
        self.t_from_fod = None
        if tissue_affine is not None:
            self.t_from_fod = np.linalg.inv(tissue_affine) @ affine  # FOD voxel → tissue voxel
        self.mask = mask.astype(bool)
        self.affine = affine
        self.lin_inv = np.linalg.inv(affine[:3, :3])
        lmax = lmax_from_n(self.f.shape[-1])
        h = fibonacci_hemisphere(n_sphere // 2)
        self.dirs = np.vstack([h, -h])
        self.B = sh_basis(self.dirs, lmax).astype(np.float32)
        zmin = np.argwhere(self.mask)
        w = zmin @ affine[:3, :3].T + affine[:3, 3]
        self.z_floor = float(np.percentile(w[:, 2], 0.5))  # inferior boundary (brainstem exit)

    def _corners(self, p):
        base = np.floor(p).astype(int)
        frac = p - base
        off = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
        idx = np.clip(base[:, None] + off[None], 0, self.shape - 1)
        w = np.prod(np.where(off[None], frac[:, None], 1 - frac[:, None]), -1)
        return idx, w

    def sh_at(self, p):
        idx, w = self._corners(p)
        return np.einsum("nc,ncs->ns", w, self.f[idx[..., 0], idx[..., 1], idx[..., 2]])

    def tissue_at(self, p):
        if self.t_from_fod is not None:
            q = p @ self.t_from_fod[:3, :3].T + self.t_from_fod[:3, 3]
            base = np.floor(q).astype(int)
            frac = q - base
            off = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
            idx = base[:, None] + off[None]
            inside = np.all((idx >= 0) & (idx < self.t_shape), -1)
            idx = np.clip(idx, 0, self.t_shape - 1)
            w = np.prod(np.where(off[None], frac[:, None], 1 - frac[:, None]), -1) * inside
            return np.einsum("nc,nct->nt", w, self.t[idx[..., 0], idx[..., 1], idx[..., 2]])
        idx, w = self._corners(p)
        return np.einsum("nc,nct->nt", w, self.t[idx[..., 0], idx[..., 1], idx[..., 2]])

    def inside(self, p):
        v = np.rint(p).astype(int)
        ok = np.all((v >= 0) & (v < self.shape), 1)
        out = np.zeros(len(p), bool)
        out[ok] = self.mask[tuple(v[ok].T)]
        return out

    def world(self, p):
        return p @ self.affine[:3, :3].T + self.affine[:3, 3]


def _sample_dirs(field: FODField, sh, prev, cos_max, cutoff, rng, k=64):
    """Draw one direction per streamline within the cone around prev, ∝ FOD amplitude."""
    n = len(sh)
    out = np.zeros((n, 3))
    ok = np.zeros(n, bool)
    # candidate directions: random sphere points, kept if inside the cone (rejection), k per row
    cand_idx = rng.integers(0, len(field.dirs), size=(n, k * 8))
    cand = field.dirs[cand_idx]
    within = np.einsum("nkd,nd->nk", cand, prev) >= cos_max
    # keep the first k valid candidates per row
    order = np.argsort(~within, axis=1, kind="stable")[:, :k]
    sel = np.take_along_axis(cand_idx, order, 1)
    valid = np.take_along_axis(within, order, 1)
    amp = np.einsum("nks,ns->nk", field.B[sel], sh)
    amp = np.where(valid & (amp > cutoff), amp, 0.0)
    tot = amp.sum(1)
    has = tot > 0
    if has.any():
        u = rng.random(has.sum()) * tot[has]
        cs = np.cumsum(amp[has], 1)
        pick = (cs < u[:, None]).sum(1)
        pick = np.minimum(pick, k - 1)
        out[has] = field.dirs[sel[has, pick]]
        ok[has] = True
    return out, ok


def _track_half(field, p0, v0, prm: ProbParams, rng):
    n = len(p0)
    max_steps = int(prm.max_length_mm / prm.step_mm) + 1
    pts = [p0.copy()]
    p, v = p0.copy(), v0.copy()
    alive = np.ones(n, bool)
    status = np.zeros(n, np.int8)  # 0 running, 1 accepted end, -1 rejected
    cos_max = np.cos(np.radians(prm.angle_deg))
    nsteps = np.zeros(n, int)
    for s in range(max_steps):
        a = np.flatnonzero(alive)
        if not len(a):
            break
        sh = field.sh_at(p[a])
        d, ok = _sample_dirs(field, sh, v[a], cos_max, prm.cutoff, rng)
        tis = field.tissue_at(p[a])
        # FOD vanished: accept inside subcortical GM, otherwise reject
        stop = ~ok
        status[a[stop & (tis[:, 1] > 0.5)]] = 1
        status[a[stop & ~(tis[:, 1] > 0.5)]] = -1
        alive[a[stop]] = False
        a, d = a[ok], d[ok]
        newp = p[a] + (prm.step_mm * d) @ field.lin_inv.T
        inside = field.inside(newp)
        exit_inf = ~inside & (np.zeros(len(newp), bool) if prm.inferior_exit_mm is None else
                              field.world(newp)[:, 2] < field.z_floor + prm.inferior_exit_mm)
        status[a[~inside & exit_inf]] = 1
        status[a[~inside & ~exit_inf]] = -1
        alive[a[~inside]] = False
        a, d, newp = a[inside], d[inside], newp[inside]
        t2 = field.tissue_at(newp)
        p[a], v[a] = newp, d
        nsteps[a] += 1
        step_pts = np.full((n, 3), np.nan, np.float32)
        step_pts[a] = newp
        pts.append(step_pts)
        to_gm = t2[:, 0] > 0.5        # entered cortex: accept, crop here (GM–WM interface)
        to_csf = t2[:, 3] > 0.5
        status[a[to_gm]] = 1
        status[a[to_csf & ~to_gm]] = -1
        alive[a[to_gm | to_csf]] = False
    status[alive] = -1  # exceeded maximum length
    return np.stack(pts, 1), status


class _TorchField:
    """FODField on the GPU: same trilinear sampling and ACT tests, as tensors."""

    def __init__(self, field: FODField):
        import torch
        from .accel import as_tensor
        self.torch = torch
        self.f = as_tensor(field.f.reshape(-1, field.f.shape[-1]))
        self.t = as_tensor(field.t.reshape(-1, field.t.shape[-1]))
        self.mask = as_tensor(field.mask.reshape(-1)).bool()
        self.dev = self.f.device
        self.shape = torch.as_tensor(field.shape, device=self.dev)
        self.t_shape = torch.as_tensor(field.t_shape, device=self.dev)
        self.t_from_fod = None if field.t_from_fod is None else as_tensor(field.t_from_fod)
        self.lin_inv = as_tensor(field.lin_inv)
        self.aff = as_tensor(field.affine)
        self.dirs = as_tensor(field.dirs)
        self.B = as_tensor(field.B)
        self.z_floor = field.z_floor
        self.off = torch.as_tensor([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], device=self.dev)

    def _lin(self, idx, shape):
        return (idx[..., 0] * shape[1] + idx[..., 1]) * shape[2] + idx[..., 2]

    def _interp(self, q, table, shape, outside_zero):
        torch = self.torch
        base = torch.floor(q)
        frac = q - base
        idx = base.long()[:, None] + self.off[None]
        w = torch.prod(torch.where(self.off[None].bool(), frac[:, None], 1 - frac[:, None]), -1)
        if outside_zero:
            w = w * torch.all((idx >= 0) & (idx < shape), -1)
        idx = torch.minimum(torch.clamp(idx, min=0), shape - 1)
        return torch.einsum("nc,ncs->ns", w, table[self._lin(idx, shape)])

    def sh_at(self, p):
        return self._interp(p, self.f, self.shape, False)

    def tissue_at(self, p):
        if self.t_from_fod is not None:
            q = p @ self.t_from_fod[:3, :3].T + self.t_from_fod[:3, 3]
            return self._interp(q, self.t, self.t_shape, True)
        return self._interp(p, self.t, self.shape, False)

    def inside(self, p):
        torch = self.torch
        v = torch.round(p).long()
        ok = torch.all((v >= 0) & (v < self.shape), 1)
        out = torch.zeros(len(p), dtype=torch.bool, device=self.dev)
        out[ok] = self.mask[self._lin(v[ok], self.shape)]
        return out

    def world_z(self, p):
        return p @ self.aff[2, :3] + self.aff[2, 3]


def _sample_dirs_torch(tf: _TorchField, sh, prev, cos_max, cutoff, gen, k=64):
    """GPU version of _sample_dirs: k random in-cone directions, drawn ∝ FOD amplitude."""
    torch = tf.torch
    n = len(sh)
    cand_idx = torch.randint(0, len(tf.dirs), (n, k * 8), device=tf.dev, generator=gen)
    within = (tf.dirs[cand_idx] * prev[:, None, :]).sum(-1) >= cos_max
    # keep k valid candidates per row (the candidates are random, so which k does not matter)
    key = within.float() + 0.5 * torch.rand(within.shape, device=tf.dev, generator=gen)
    order = torch.topk(key, k, dim=1).indices
    sel = torch.gather(cand_idx, 1, order)
    valid = torch.gather(within, 1, order)
    amp = torch.einsum("nks,ns->nk", tf.B[sel], sh)
    amp = torch.where(valid & (amp > cutoff), amp, torch.zeros_like(amp))
    tot = amp.sum(1)
    has = tot > 0
    out = torch.zeros(n, 3, device=tf.dev)
    u = torch.rand(n, device=tf.dev, generator=gen) * tot
    pick = torch.clamp((torch.cumsum(amp, 1) < u[:, None]).sum(1), max=k - 1)
    chosen = tf.dirs[sel[torch.arange(n, device=tf.dev), pick]]
    out = torch.where(has[:, None], chosen, out)
    return out, has


def _empty_cache(torch):
    """Return cached GPU blocks to the system. The per-step tensors shrink as streamlines stop,
    so the caching allocator otherwise keeps a block of every size it has seen."""
    try:
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _track_half_torch(tf: _TorchField, p0, v0, prm: ProbParams, gen):
    torch = tf.torch
    n = len(p0)
    max_steps = int(prm.max_length_mm / prm.step_mm) + 1
    pts = [p0.clone()]
    p, v = p0.clone(), v0.clone()
    alive = torch.ones(n, dtype=torch.bool, device=tf.dev)
    status = torch.zeros(n, dtype=torch.int8, device=tf.dev)
    cos_max = float(np.cos(np.radians(prm.angle_deg)))
    for step in range(max_steps):
        a = torch.nonzero(alive)[:, 0]
        if len(a) == 0:
            break
        if step and step % 64 == 0:
            _empty_cache(torch)
        sh = tf.sh_at(p[a])
        d, ok = _sample_dirs_torch(tf, sh, v[a], cos_max, prm.cutoff, gen)
        tis = tf.tissue_at(p[a])
        stop = ~ok
        sgm = tis[:, 1] > 0.5
        status[a[stop & sgm]] = 1
        status[a[stop & ~sgm]] = -1
        alive[a[stop]] = False
        a, d = a[ok], d[ok]
        newp = p[a] + (prm.step_mm * d) @ tf.lin_inv.T
        inside = tf.inside(newp)
        if prm.inferior_exit_mm is None:
            exit_inf = torch.zeros_like(inside)
        else:
            exit_inf = ~inside & (tf.world_z(newp) < tf.z_floor + prm.inferior_exit_mm)
        status[a[~inside & exit_inf]] = 1
        status[a[~inside & ~exit_inf]] = -1
        alive[a[~inside]] = False
        a, d, newp = a[inside], d[inside], newp[inside]
        t2 = tf.tissue_at(newp)
        p[a], v[a] = newp, d
        step_pts = torch.full((n, 3), float("nan"), device=tf.dev)
        step_pts[a] = newp
        pts.append(step_pts)
        to_gm = t2[:, 0] > 0.5
        to_csf = t2[:, 3] > 0.5
        status[a[to_gm]] = 1
        status[a[to_csf & ~to_gm]] = -1
        alive[a[to_gm | to_csf]] = False
    status[alive] = -1
    return torch.stack(pts, 1), status


@gpu_fallback
def track_probabilistic(fod, tissues, mask, affine, seed_mask, params: ProbParams | None = None,
                        log=lambda m: None, tissue_affine=None):
    """Returns list of streamlines (world mm) satisfying the ACT rules and length limits.

    With ``tissue_affine`` the tissue map and the seed mask are on that (finer) grid. On a GPU
    (see :mod:`dmriplat.accel`) the same algorithm runs as tensors; its random numbers come
    from PyTorch's generator, so the streamlines are statistically equivalent, not identical."""
    prm = params or ProbParams()
    rng = np.random.default_rng(prm.seed)
    field = FODField(fod, tissues, mask, affine, prm.n_sphere, tissue_affine)
    from .accel import gpu_enabled
    if gpu_enabled():
        return _track_probabilistic_torch(field, seed_mask, affine, prm, rng, log, tissue_affine)
    seeds_vox = np.argwhere(seed_mask).astype(float)
    if tissue_affine is not None:  # seed voxels of the tissue grid, expressed in FOD voxel coordinates
        to_fod = np.linalg.inv(affine) @ tissue_affine
        seeds_vox = seeds_vox @ to_fod[:3, :3].T + to_fod[:3, 3]
        jitter = np.abs(np.diag(to_fod[:3, :3]))
    else:
        jitter = np.ones(3)
    kept, tried = [], 0
    while len(kept) < prm.n_tracts and tried < 200 * prm.n_tracts:
        p0 = seeds_vox[rng.integers(len(seeds_vox), size=prm.batch)] + rng.uniform(-0.5, 0.5, (prm.batch, 3)) * jitter
        tried += prm.batch
        sh = field.sh_at(p0)
        v0, ok = _sample_dirs(field, sh, np.tile([0, 0, 1.0], (prm.batch, 1)), -1.0, prm.cutoff, rng, k=128)
        p0, v0 = p0[ok], v0[ok]
        fwd, sf = _track_half(field, p0, v0, prm, rng)
        bwd, sb = _track_half(field, p0, -v0, prm, rng)
        good = (sf == 1) & (sb == 1)
        for i in np.flatnonzero(good):
            f = fwd[i][~np.isnan(fwd[i, :, 0])]
            b = bwd[i, 1:][~np.isnan(bwd[i, 1:, 0])][::-1]
            line = np.vstack([b, f])
            L = (len(line) - 1) * prm.step_mm
            if prm.min_length_mm <= L <= prm.max_length_mm:
                kept.append(field.world(line).astype(np.float32))
                if len(kept) >= prm.n_tracts:
                    break
        log(f"  {len(kept)} / {prm.n_tracts} streamlines from {tried} seeds")
    return kept, {"seeds": tried, "streamlines": len(kept)}


def _track_probabilistic_torch(field, seed_mask, affine, prm, rng, log, tissue_affine):
    import torch
    from .accel import as_tensor, device
    tf = _TorchField(field)
    gen = torch.Generator(device=device())
    gen.manual_seed(prm.seed)
    seeds_vox = np.argwhere(seed_mask).astype(float)
    if tissue_affine is not None:
        to_fod = np.linalg.inv(affine) @ tissue_affine
        seeds_vox = seeds_vox @ to_fod[:3, :3].T + to_fod[:3, 3]
        jitter = np.abs(np.diag(to_fod[:3, :3]))
    else:
        jitter = np.ones(3)
    kept, tried = [], 0
    # seeds per batch: at most gpu_batch, and no more than ~10 % of free memory allows
    # (per seed: two point histories of max_steps × 3 float32, plus the sampling temporaries)
    from .accel import available_memory_gb
    max_steps = int(prm.max_length_mm / prm.step_mm) + 1
    per_seed = 2 * max_steps * 12 + 64 * 8 * 16 + 64 * tf.B.shape[1] * 4 * 2
    batch = int(max(500, min(prm.batch, prm.gpu_batch, 0.1 * available_memory_gb() * 1e9 / per_seed)))
    while len(kept) < prm.n_tracts and tried < 200 * prm.n_tracts:
        p0 = seeds_vox[rng.integers(len(seeds_vox), size=batch)] + rng.uniform(-0.5, 0.5, (batch, 3)) * jitter
        tried += batch
        p0 = as_tensor(p0)
        sh = tf.sh_at(p0)
        up = torch.zeros(batch, 3, device=tf.dev)
        up[:, 2] = 1.0
        v0, ok = _sample_dirs_torch(tf, sh, up, -1.0, prm.cutoff, gen, k=128)
        p0, v0 = p0[ok], v0[ok]
        fwd, sf = _track_half_torch(tf, p0, v0, prm, gen)
        bwd, sb = _track_half_torch(tf, p0, -v0, prm, gen)
        good = torch.nonzero((sf == 1) & (sb == 1))[:, 0]
        fwd, bwd = fwd[good].cpu().numpy(), bwd[good].cpu().numpy()
        for i in range(len(good)):
            f = fwd[i][~np.isnan(fwd[i, :, 0])]
            b = bwd[i, 1:][~np.isnan(bwd[i, 1:, 0])][::-1]
            line = np.vstack([b, f]).astype(np.float64)
            L = (len(line) - 1) * prm.step_mm
            if prm.min_length_mm <= L <= prm.max_length_mm:
                kept.append(field.world(line).astype(np.float32))
                if len(kept) >= prm.n_tracts:
                    break
        del fwd, bwd, sf, sb, p0, v0, sh
        _empty_cache(torch)
        log(f"  {len(kept)} / {prm.n_tracts} streamlines from {tried} seeds")
    return kept, {"seeds": tried, "streamlines": len(kept), "gpu_batch": batch}

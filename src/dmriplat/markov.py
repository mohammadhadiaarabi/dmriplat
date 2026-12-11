"""Markov (absorbing-chain) tractography: bundles and connectomes as exact expectations over
infinitely many probabilistic streamlines, with no sampling.

The idea and its formulation follow MPAT (Markov probabilistic absorbing tractography,
J. Kruper / rokemlab, https://github.com/rokemlab/mpat, BSD-2-Clause) and the transition-path
theory it builds on (Kemeny & Snell 1960, *Finite Markov Chains*; E & Vanden-Eijnden 2006).
This is an independent implementation on dmriplat's own FODs, tissues and bundle
definitions; no MPAT code is used, and it differs from MPAT where noted below.

The chain
---------
A probabilistic tracker's state, where the walker is and which way it is heading, evolves as a
Markov chain. A state is (white-matter voxel v, direction class b), b one of the 26 directions
to the voxel's neighbours (the walker's memory, which lets it cross a crossing instead of
turning at random). Grey matter, the edge of the brain mask and (for bundles) the bundle's end
regions are absorbing; CSF is never entered; white matter outside a bundle's corridor kills
the walker (an invalid streamline).

Transitions. X_v(d) is voxel v's FOD on a sphere of directions, clipped at zero, values below
5 % of its maximum zeroed, normalised to sum 1; Y_v(d) = Σ_{e ∈ cone(d)} X_v(e) its sum over
the cone of directions within the turning angle. A walker heading e turns to d with probability
X_v(d)/Y_v(e), d ∈ cone(e). A state knows only its class b, not the exact heading: within the
class the heading is spread as q_{v,b}(e) ∝ X_v(e) Y_v(e) (as MPAT does). Each step is a hop of
one voxel length (the smallest voxel side) in direction d from a uniformly distributed point of
the voxel, which lands in the neighbour offset o with probability Π_k (|δ_k| if o_k = sign δ_k,
1 − |δ_k| if o_k = 0), δ the hop in voxel units (o = 0: the walker stays in the voxel). The new
state is (v + o, class(d)). The hop is weighted by the look-ahead Y_{v+o}(d) of the voxel it
lands in ("doubleODF", similar to iFOD2) and every outcome is renormalised; hops into CSF have
weight 0, so their probability is shared among the walker's other hops.

Difference from MPAT: MPAT enumerates every hop sequence inside a voxel with exact start-point
volumes (MITTENS geometry, Cieslak et al. 2018) and can carry a sub-voxel position (spatial
moments). Here each step restarts from a uniform position in the voxel, a single-hop model
(MPAT's documentation notes that without moments bundles come out wider than streamline
bundles; the same holds here).

Solving. With Q the transient-to-transient and R the transient-to-absorbing transition
matrices, the probability of ending in a target set T from every state is h = (I − Q)⁻¹ R 1_T
(one "backward" solve) and the expected number of visits to every state from a launch
distribution x0 is (I − Qᵀ)⁻¹ x0 (one "forward" solve). Both are computed by fixed-point
iteration (the walkers' remaining mass shrinks every step), with BiCGSTAB taking over when
that is slow.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy import sparse

from .models import sh as shm

OUTSIDE, WM, GM, CSF = 0, 1, 2, 3

OFFSETS = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)
                    if (i, j, k) != (0, 0, 0)], int)                      # the 26 classes
_STAY = 26
_OFF27 = np.vstack([OFFSETS, [0, 0, 0]])


# ----------------------------------------------------------------------------- geometry
@dataclass
class Geometry:
    dirs: np.ndarray          # (Nd, 3) world unit vectors (full sphere, antipodal pairs)
    cls: np.ndarray           # (Nd,) direction class of each direction
    opp: np.ndarray           # (26,) opposite class
    cone: np.ndarray          # (Nd, Nd) float32, 1 where the angle is within the turning angle
    hops: list                # per direction: [(offset index 0..26, probability)]
    step_mm: float
    centres: np.ndarray       # (26, 3) world unit vectors of the classes
    angle_deg: float


def geometry(affine: np.ndarray, angle_deg: float = 35.0, n_half: int = 160) -> Geometry:
    A = np.asarray(affine, float)[:3, :3]
    h = shm.fibonacci_hemisphere(n_half)
    dirs = np.vstack([h, -h])
    cen = OFFSETS @ A.T
    cen /= np.linalg.norm(cen, axis=1, keepdims=True)
    cls = np.argmax(dirs @ cen.T, axis=1)
    opp = np.array([int(np.flatnonzero((OFFSETS == -o).all(1))[0]) for o in OFFSETS])
    cone = (dirs @ dirs.T >= np.cos(np.radians(angle_deg))).astype(np.float32)
    vox = np.sqrt((A ** 2).sum(0))
    step = float(vox.min())
    disp = dirs * step @ np.linalg.inv(A).T                       # hop in voxel units
    hops = []
    for dv in disp:
        p = np.clip(np.abs(dv), 0, 1)
        sg = np.sign(dv).astype(int)
        out = {}
        for mask in range(8):
            o = np.array([sg[k] if (mask >> k) & 1 else 0 for k in range(3)])
            pr = np.prod([p[k] if (mask >> k) & 1 else 1 - p[k] for k in range(3)])
            if pr <= 1e-9:
                continue
            idx = _STAY if not o.any() else int(np.flatnonzero((OFFSETS == o).all(1))[0])
            out[idx] = out.get(idx, 0.0) + pr
        hops.append(sorted(out.items()))
    return Geometry(dirs, cls, opp, cone, hops, step, cen, angle_deg)


# ----------------------------------------------------------------------------- tissue
def roles_from_tissues(tissues: np.ndarray, mask: np.ndarray, wm_threshold: float = 0.4) -> np.ndarray:
    """Voxel roles from tissue fractions (…, 4) = (cortical GM, subcortical GM, WM, CSF), as
    pyAFQ's / MPAT's tracker decides: white matter where WM > ``wm_threshold``, otherwise grey
    matter where GM ≥ CSF, otherwise CSF; outside the mask the brain edge (absorbing)."""
    t = np.nan_to_num(np.asarray(tissues, np.float32))
    r = np.full(mask.shape, OUTSIDE, np.int8)
    m = np.asarray(mask, bool)
    gm = t[..., 0] + t[..., 1]
    r[m] = CSF
    r[m & (gm >= t[..., 3])] = GM
    r[m & (t[..., 2] > wm_threshold)] = WM
    return r


def roles_from_fa(fa: np.ndarray, mask: np.ndarray, md: np.ndarray | None = None, wm_fa: float = 0.2,
                  csf_md: float = 2.0e-3) -> np.ndarray:
    """Fallback without a tissue model: WM where FA > ``wm_fa``, CSF where MD > ``csf_md`` (mm²/s),
    grey matter elsewhere in the mask."""
    m = np.asarray(mask, bool)
    r = np.full(m.shape, OUTSIDE, np.int8)
    r[m] = GM
    if md is not None:
        mdv = np.nan_to_num(md)
        if np.nanmedian(mdv[m]) > 0.1:            # µm²/ms → mm²/s
            mdv = mdv * 1e-3
        r[m & (mdv > csf_md)] = CSF
    r[m & (np.nan_to_num(fa) > wm_fa)] = WM
    return r


def tissues_on_grid(five_tt: np.ndarray, tt_affine: np.ndarray, shape, affine) -> np.ndarray:
    """5TT (or 4-channel) tissue fractions resampled (trilinear) to another grid → (…, 4)."""
    from scipy import ndimage
    M = np.linalg.inv(tt_affine) @ affine
    ijk = np.indices(shape).reshape(3, -1).T
    q = (ijk @ M[:3, :3].T + M[:3, 3]).T
    return np.stack([ndimage.map_coordinates(np.asarray(five_tt[..., c], np.float32), q, order=1, mode="nearest")
                     .reshape(shape) for c in range(4)], -1)


# ----------------------------------------------------------------------------- the chain
@dataclass
class Chain:
    Q: sparse.csr_matrix              # (n_states, n_states), state = class * n_wm + voxel
    R: sparse.csr_matrix              # (n_states, n_absorbers)
    absorbers: np.ndarray             # linear voxel index of each absorber column
    wm_index: np.ndarray              # linear voxel index of each transient voxel
    X: np.ndarray                     # (n_wm, Nd) normalised FOD on the sphere
    geom: Geometry
    shape: tuple
    affine: np.ndarray
    info: dict = field(default_factory=dict)
    _QT: sparse.csr_matrix | None = None

    @property
    def n(self) -> int:
        return len(self.wm_index)

    @property
    def n_states(self) -> int:
        return 26 * self.n

    @property
    def QT(self) -> sparse.csr_matrix:
        if self._QT is None:
            self._QT = self.Q.T.tocsr()
        return self._QT

    def anti(self) -> np.ndarray:
        """State index of the same voxel heading the opposite way."""
        n = self.n
        return (self.geom.opp[:, None] * n + np.arange(n)[None]).reshape(-1)

    def launch(self, seed_voxels: np.ndarray | None = None) -> np.ndarray:
        """Launch distribution of one seed per voxel: p(v, b) = FOD mass in class b (sums to 1
        per voxel; the same in opposite classes)."""
        P = np.zeros((26, self.n), np.float64)
        for b in range(26):
            P[b] = self.X[:, self.geom.cls == b].sum(1)
        s = P.sum(0)
        P = np.where(s > 0, P / np.maximum(s, 1e-30), 0)
        if seed_voxels is not None:
            P *= np.asarray(seed_voxels, float)[None]
        return P.reshape(-1)

    def to_volume(self, per_state: np.ndarray) -> np.ndarray:
        """Sum over classes, written into the image grid."""
        v = np.zeros(int(np.prod(self.shape)), np.float32)
        v[self.wm_index] = np.asarray(per_state).reshape(26, self.n).sum(0)
        return v.reshape(self.shape)

    def absorber_mask(self, mask: np.ndarray) -> np.ndarray:
        return np.asarray(mask, bool).reshape(-1)[self.absorbers].astype(np.float64)


def build_chain(fod: np.ndarray, affine: np.ndarray, roles: np.ndarray, *, active: np.ndarray | None = None,
                absorb: np.ndarray | None = None, angle_deg: float = 35.0, n_half: int = 160,
                double_odf: bool = True, fod_threshold: float = 0.05, prune: float = 1e-3,
                max_length_mm: float = 2000.0, log=lambda m: None) -> Chain:
    """Assemble Q and R.

    ``roles``: OUTSIDE / WM / GM / CSF per voxel. ``active``: white matter outside it kills the
    walker (a bundle's corridor; None: all white matter). ``absorb``: voxels that absorb walkers
    whatever their tissue (a bundle's end regions). ``prune``: transitions below this probability
    are dropped and the rest of the row rescaled to the same total (PIOP2: removes 44 % of the
    transitions and 0.6 % of the probability; halves memory and solve time)."""
    t0 = time.time()
    shape = roles.shape
    nvox = int(np.prod(shape))
    G = geometry(affine, angle_deg, n_half)
    Nd = len(G.dirs)
    roles = np.asarray(roles, np.int8)
    absorb = np.zeros(shape, bool) if absorb is None else np.asarray(absorb, bool)
    act = np.ones(shape, bool) if active is None else np.asarray(active, bool)
    transient = (roles == WM) & act & ~absorb
    wm_lin = np.flatnonzero(transient.reshape(-1))
    n = len(wm_lin)
    if n == 0:
        raise ValueError("no white-matter voxels to walk in")
    # outcome of entering each voxel: 0 transient, 1 absorbing, 2 blocked (CSF), 3 killed
    kind = np.full(nvox, 3, np.int8)
    rl = roles.reshape(-1)
    kind[rl == CSF] = 2
    kind[(rl == GM) | (rl == OUTSIDE)] = 1
    kind[absorb.reshape(-1) & (rl != CSF)] = 1
    kind[wm_lin] = 0
    pos = np.full(nvox, -1, np.int64)
    pos[wm_lin] = np.arange(n)
    ijk = np.stack(np.unravel_index(wm_lin, shape), 1)
    tgt = np.empty((27, n), np.int64)           # linear index of each neighbour (-1 outside the grid)
    for o, off in enumerate(_OFF27):
        q = ijk + off
        ok = ((q >= 0) & (q < np.array(shape))).all(1)
        lin = np.full(n, -1, np.int64)
        lin[ok] = np.ravel_multi_index(q[ok].T, shape)
        tgt[o] = lin
    tkind = np.where(tgt >= 0, kind[np.maximum(tgt, 0)], 1)          # outside the grid: edge
    tabs = np.where(tgt >= 0, tgt, wm_lin[None])                     # absorber voxel (edge: source)
    tpos = np.where(tgt >= 0, pos[np.maximum(tgt, 0)], -1)

    lmax = shm.lmax_from_n(fod.shape[-1])
    B = shm.sh_basis(G.dirs, lmax).astype(np.float32)
    F = np.asarray(fod, np.float32).reshape(-1, fod.shape[-1])[wm_lin]
    X = np.clip(F @ B.T, 0, None)
    X[X < fod_threshold * X.max(1, keepdims=True)] = 0
    s = X.sum(1, keepdims=True)
    X = np.where(s > 0, X / np.maximum(s, 1e-30), 0).astype(np.float32)
    Y = X @ G.cone                                                   # cone sums (cone is symmetric)
    ybar = float(G.cone.sum(1).mean() / Nd)                          # look-ahead into an absorber
    delta = 1e-4 / Nd
    Z = np.zeros((26, n))
    killed = np.zeros((26, n))
    qblocks, rblocks = [], []
    for b in range(26):
        eb = np.flatnonzero(G.cls == b)
        Xb = (X[:, eb] + delta) * (Y[:, eb] > 0)
        Nb = (Xb * Y[:, eb]).sum(1)
        Kb = (Xb @ G.cone[eb]) / np.maximum(Nb, 1e-30)[:, None]
        Kb[Nb <= 0] = 0
        cand = np.flatnonzero(G.cone[eb].any(0))
        acc = {}                               # (offset, class) → weights over the voxels (dense)
        absorb_w = np.zeros((27, n), np.float32)
        for d in cand:
            w = X[:, d] * Kb[:, d]
            if not (w > 0).any():
                continue
            c = int(G.cls[d])
            for o, g in G.hops[d]:
                if o == _STAY:
                    L = Y[:, d] if double_odf else 1.0
                    val = w * (g * L)
                    a = acc.setdefault((o, c), np.zeros(n, np.float32))
                    a += val
                    Z[b] += val
                    continue
                k = tkind[o]
                if double_odf:
                    L = np.where(k == 0, Y[np.maximum(tpos[o], 0), d], np.where((k == 1) | (k == 3), ybar, 0))
                else:
                    L = (k != 2).astype(np.float32)
                val = w * (g * L)
                Z[b] += val
                a = acc.setdefault((o, c), np.zeros(n, np.float32))
                a += np.where(k == 0, val, 0)
                absorb_w[o] += np.where(k == 1, val, 0)
                killed[b] += np.where(k == 3, val, 0)
        zb = Z[b]
        ib = np.where(zb > 0, 1 / np.maximum(zb, 1e-300), 0)
        e64 = np.zeros(0, np.int64)
        bq_r, bq_c, bq_v = [e64], [e64], [np.zeros(0)]
        for (o, c), a in acc.items():
            pa = a * ib
            v = np.flatnonzero(pa >= max(prune, 1e-300))
            cols = c * n + (v if o == _STAY else tpos[o, v])
            bq_r.append(v); bq_c.append(cols); bq_v.append(pa[v])
        del acc
        br_r, br_c, br_v = [e64], [e64], [np.zeros(0)]
        for o in range(26):
            pa = absorb_w[o] * ib
            v = np.flatnonzero(pa >= max(prune, 1e-300))
            br_r.append(v); br_c.append(tabs[o, v]); br_v.append(pa[v])
        killed[b] *= ib
        qb = sparse.csr_matrix((np.concatenate(bq_v).astype(np.float64),
                                (np.concatenate(bq_r), np.concatenate(bq_c))), shape=(n, 26 * n))
        rb = sparse.csr_matrix((np.concatenate(br_v).astype(np.float64),
                                (np.concatenate(br_r), np.concatenate(br_c))), shape=(n, nvox))
        qb.sum_duplicates()
        rb.sum_duplicates()
        # rescale each row to its total before pruning (absorption + transitions; killing kept)
        tot = 1 - killed[b]
        kept = np.asarray(qb.sum(1)).ravel() + np.asarray(rb.sum(1)).ravel()
        sc = np.where((kept > 0) & (zb > 0), tot / np.maximum(kept, 1e-300), 0)
        qblocks.append(sparse.diags(sc) @ qb)
        rblocks.append(sparse.diags(sc) @ rb)
    Q = sparse.vstack(qblocks, format="csr")
    del qblocks
    Rfull = sparse.vstack(rblocks, format="csr")
    absorbers = np.flatnonzero(np.asarray(Rfull.getnnz(axis=0)) > 0)
    R = Rfull[:, absorbers].tocsr()
    del Rfull
    # A per-step stopping probability step / max_length_mm (a geometric maximum length) keeps
    # (I − Q) invertible: without it, white matter walled in by CSF (around the ventricles in a
    # corpus-callosum corridor, ds001226 CON01) forms closed loops that walkers never leave, the
    # solve diverges and densities become NaN. 2 m changes a 150 mm bundle's count by ≈ 7 %.
    eps = min(G.step_mm / max_length_mm, 0.5) if max_length_mm else 0.0
    if eps:
        Q = (Q * (1 - eps)).tocsr()
        R = (R * (1 - eps)).tocsr()
    Zf = Z.reshape(-1)
    kill = killed.reshape(-1)
    dead = float((Zf <= 0).mean())
    info = {"white_matter_voxels": n, "states": 26 * n, "transitions": int(Q.nnz + R.nnz),
            "angle_deg": angle_deg, "sphere_directions": Nd, "step_mm": round(G.step_mm, 3),
            "double_odf": double_odf, "prune": prune, "stop_per_step": round(eps, 6), "states_without_continuation": round(dead, 4),
            "mean_kill_probability_per_step": round(float(kill.mean()), 5),
            "build_seconds": round(time.time() - t0, 1)}
    log(f"  Markov chain: {n} white-matter voxels, {26 * n} states, {Q.nnz + R.nnz} transitions "
        f"({info['build_seconds']} s)")
    return Chain(Q, R, absorbers, wm_lin, X, G, tuple(shape), np.asarray(affine, float), info)


# ----------------------------------------------------------------------------- solvers
def _step_fn(M: sparse.csr_matrix, dtype):
    """y, max|y − x|, max|y| for y = b + M x: the Rust kernel (parallel, float32) when installed,
    else SciPy."""
    from .accel import kernels
    K = kernels()
    if dtype == np.float32 and K is not None and hasattr(K, "chain_step"):
        ip = M.indptr.astype(np.int64)
        ix = M.indices.astype(np.int32)
        dv = M.data.astype(np.float32)

        def step(x, b):
            return K.chain_step(ip, ix, dv, np.ascontiguousarray(x), b)
        return step, "rust"
    Md = M.astype(dtype) if M.dtype != dtype else M

    def step(x, b):
        y = Md @ x
        y += b
        return y, float(np.abs(y - x).max()), float(np.abs(y).max())
    return step, "scipy"


def _solve(M: sparse.csr_matrix, b: np.ndarray, tol: float, max_power: int, info: dict | None,
           dtype=np.float64):
    """x = b + M x, i.e. (I − M) x = b, for b of shape (n,) or (n, k): fixed-point iteration
    (the walkers' remaining mass shrinks every step), BiCGSTAB when that is slow."""
    from scipy.sparse.linalg import LinearOperator, bicgstab
    b2 = np.ascontiguousarray(np.asarray(b, dtype))
    one = b2.ndim == 1
    if one:
        b2 = b2[:, None]
    step, engine = _step_fn(M, dtype)
    x = b2.copy()
    it = 0
    for it in range(1, max_power + 1):
        x_new, diff, top = step(x, b2)
        x = x_new
        if diff <= tol * max(1.0, top):
            break
    else:
        n = M.shape[0]
        op = LinearOperator((n, n), matvec=lambda y: y - M @ y, dtype=np.float64)
        x = x.astype(np.float64)
        for j in range(x.shape[1]):
            sol, flag = bicgstab(op, b2[:, j].astype(np.float64), x0=x[:, j], rtol=tol, maxiter=2000)
            x[:, j] = sol
        if info is not None:
            info["krylov"] = info.get("krylov", 0) + x.shape[1]
    if info is not None:
        info["iterations"] = max(info.get("iterations", 0), it)
        info["engine"] = engine
    return x[:, 0] if one else x


def backward(chain: Chain, r: np.ndarray, tol: float = 1e-8, max_power: int = 1500, info=None) -> np.ndarray:
    """Probability, from every state, of being absorbed with reward ``r`` (n_states[, k]): (I−Q)⁻¹ r."""
    return _solve(chain.Q, r, tol, max_power, info)


def forward(chain: Chain, x0: np.ndarray, tol: float = 1e-8, max_power: int = 1500, info=None) -> np.ndarray:
    """Expected visits to every state from launch distribution ``x0``: (I−Qᵀ)⁻¹ x0."""
    return _solve(chain.QT, x0, tol, max_power, info)


# ----------------------------------------------------------------------------- Monte Carlo (tests)
def simulate(chain: Chain, x0: np.ndarray, n_walkers: int, seed: int = 0, max_steps: int = 5000):
    """Sample walks from the same transitions (to check the exact solves): visit counts per
    state and absorption counts per absorber, per walker launched."""
    rng = np.random.default_rng(seed)
    Q, R = chain.Q, chain.R
    p0 = np.asarray(x0, float)
    tot = p0.sum()
    starts = rng.choice(len(p0), size=n_walkers, p=p0 / tot)
    visits = np.zeros(chain.n_states)
    ends = np.zeros(len(chain.absorbers))
    for s in starts:
        for _ in range(max_steps):
            visits[s] += 1
            qs, qe = Q.indptr[s], Q.indptr[s + 1]
            rs, re_ = R.indptr[s], R.indptr[s + 1]
            pq, pr = Q.data[qs:qe], R.data[rs:re_]
            u = rng.random()
            cq = np.cumsum(pq)
            if len(cq) and u < cq[-1]:
                s = int(Q.indices[qs + np.searchsorted(cq, u, side="right")])
                continue
            u -= cq[-1] if len(cq) else 0
            cr = np.cumsum(pr)
            if len(cr) and u < cr[-1]:
                ends[R.indices[rs + np.searchsorted(cr, u, side="right")]] += 1
            break
    return visits * tot / n_walkers, ends * tot / n_walkers


# ----------------------------------------------------------------------------- bundles
@dataclass
class BundleDef:
    """A bundle: walkers move inside ``corridor`` (white matter outside it kills them), start
    at every ``seeds`` voxel, and a streamline belongs to the bundle when one of its ends is in
    ``start`` and the other in ``end`` (the walker is absorbed when it enters either region,
    or grey matter or the brain edge there)."""
    name: str
    corridor: np.ndarray
    start: np.ndarray
    end: np.ndarray
    seeds: np.ndarray
    core: np.ndarray            # (n, 3) world mm, oriented start → end
    source: str = ""


def _voxels(points: np.ndarray, affine: np.ndarray, shape) -> np.ndarray:
    m = np.zeros(shape, bool)
    ijk = np.rint((np.asarray(points, float) - affine[:3, 3]) @ np.linalg.inv(affine[:3, :3]).T).astype(int)
    ok = ((ijk >= 0) & (ijk < np.array(shape))).all(1)
    m[tuple(ijk[ok].T)] = True
    return m


def bundle_from_streamlines(name: str, streams: list, affine: np.ndarray, shape, mask: np.ndarray,
                            to_mni=None, region: np.ndarray | None = None, corridor_vox: int = 1,
                            end_vox: int = 1, end_fraction: float = 0.03, source: str = "") -> BundleDef | None:
    """Bundle definition from reference streamlines (AutoTrack's recognised bundle, or
    streamlines tracked inside a TractSeg mask): the corridor is their voxels (or ``region``,
    e.g. the TractSeg mask) dilated by ``corridor_vox``; the two end regions are the last
    ``end_fraction`` of the oriented, longer-than-median streamlines at each end, dilated by
    ``end_vox``; seeds are the corridor's own voxels between the ends."""
    from scipy import ndimage
    from .tractometry import core as tcore
    from .tractometry import length as slen
    s = [np.asarray(x, float) for x in streams if len(x) > 2]
    if len(s) < 10:
        return None
    Ro, flip, ref = tcore(s, to_mni=to_mni)
    L = np.array([slen(x) for x in s])
    long_ = L >= np.median(L)
    k = max(1, int(round(end_fraction * Ro.shape[1])))
    a = _voxels(Ro[long_, :k].reshape(-1, 3), affine, shape)
    b = _voxels(Ro[long_, -k:].reshape(-1, 3), affine, shape)
    if end_vox:
        a = ndimage.binary_dilation(a, iterations=end_vox)
        b = ndimage.binary_dilation(b, iterations=end_vox)
    both = a & b
    a &= ~both
    b &= ~both
    base = region if region is not None else _voxels(np.concatenate(s), affine, shape)
    base = np.asarray(base, bool)
    corridor = (ndimage.binary_dilation(base, iterations=corridor_vox) if corridor_vox else base.copy()) | a | b
    seeds = base & ~a & ~b & np.asarray(mask, bool)
    if not a.any() or not b.any() or not seeds.any():
        return None
    return BundleDef(name, corridor, a, b, seeds, ref, source)


def _resample(path: np.ndarray, n: int) -> np.ndarray:
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    t = np.concatenate([[0], np.cumsum(seg)])
    if t[-1] <= 0:
        return np.repeat(path[:1], n, 0)
    u = np.linspace(0, t[-1], n)
    return np.stack([np.interp(u, t, path[:, c]) for c in range(3)], 1)


def density_core(density: np.ndarray, affine: np.ndarray, init: np.ndarray, n: int = 100, iterations: int = 2,
                 floor: float = 1e-3, sigma_nodes: float = 2.0, radius_mm: float = 12.0):
    """Bundle core from the density: start from ``init`` (the reference core), assign every
    voxel above ``floor`` × peak and within ``radius_mm`` of the core to its nearest node, move
    each node to the density-weighted centroid of its voxels, smooth along the path and resample
    to equal spacing; repeat. Returns the core (n, 3) and the voxels' world coordinates, weights,
    node assignment and distance to the core."""
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial import cKDTree
    d = np.nan_to_num(density)
    sel = d > floor * d.max() if d.max() > 0 else np.zeros(d.shape, bool)
    ijk = np.argwhere(sel)
    w = d[sel].astype(np.float64)
    xyz = ijk @ affine[:3, :3].T + affine[:3, 3]
    core = _resample(np.asarray(init, float), n)
    for _ in range(iterations):
        dist, assign = cKDTree(core).query(xyz)
        near = dist <= radius_mm
        sw = np.bincount(assign[near], w[near], n)
        new = core.copy()
        for c in range(3):
            sx = np.bincount(assign[near], w[near] * xyz[near, c], n)
            new[sw > 0, c] = sx[sw > 0] / sw[sw > 0]
        new = gaussian_filter1d(new, sigma_nodes, axis=0, mode="nearest")
        core = _resample(new, n)
    dist, assign = cKDTree(core).query(xyz)
    return core, xyz, w, assign, dist


def density_profiles(xyz, w, assign, dist, maps: dict, n: int = 100, radius_mm: float = 12.0,
                     sigma_nodes: float = 1.5) -> dict:
    """Density-weighted mean of every map at each node: each voxel within ``radius_mm`` of the
    core counts with its expected number of bundle-streamline visits, spread over the nodes
    around its nearest one with a Gaussian of ``sigma_nodes`` (so a node's value does not hinge
    on the few voxels whose nearest node it happens to be)."""
    from .tractometry import sample
    near = dist <= radius_mm
    xyz, w, assign = xyz[near], w[near], assign[near]
    k = np.arange(n)
    K = np.exp(-0.5 * ((k[None] - k[:, None]) / sigma_nodes) ** 2)        # (node, node)
    out = {}
    for name, (img, aff) in maps.items():
        v = sample(img, aff, xyz)
        ok = np.isfinite(v)
        num = K @ np.bincount(assign[ok], w[ok] * v[ok], n)
        den = K @ np.bincount(assign[ok], w[ok], n)
        out[name] = np.where(den > 0, num / np.maximum(den, 1e-300), np.nan)
    out["_weight"] = np.bincount(assign, w, n)
    return out


def solve_bundle(fod: np.ndarray, affine: np.ndarray, roles: np.ndarray, bdef: BundleDef, *,
                 angle_deg: float = 35.0, tol: float = 1e-8, n_nodes: int = 100, maps: dict | None = None,
                 log=lambda m: None) -> dict:
    """Exact bundle density: two backward solves (probability of ending in each end region) and
    two forward solves (visits of walkers whose partner half ends in the other region).

    Seeding: one streamline per seed voxel, its axis drawn from the voxel's FOD (as a pair of
    opposite directions); its two halves walk independently. With h_S, h_E the backward
    solutions and p the launch distribution, the forward launches are x_E = 2 p h_E(anti),
    x_S = 2 p h_S(anti); the bundle's expected visits are F_E h_S + F_S h_E and its expected
    number of streamlines Σ x_E h_S (per seed voxel launched)."""
    t0 = time.time()
    ch = build_chain(fod, affine, roles, active=bdef.corridor, absorb=bdef.start | bdef.end, angle_deg=angle_deg)
    seeds = bdef.seeds.reshape(-1)[ch.wm_index]
    p = ch.launch(seeds)
    aS, aE = ch.absorber_mask(bdef.start), ch.absorber_mask(bdef.end)
    info = {}
    H = backward(ch, np.stack([ch.R @ aS, ch.R @ aE], 1), tol=tol, info=info)
    anti = ch.anti()
    x0 = 2 * p[:, None] * H[anti][:, ::-1]
    Fm = forward(ch, x0, tol=tol, info=info)
    dens = Fm[:, 0] * H[:, 0] + Fm[:, 1] * H[:, 1]
    N = float((x0[:, 0] * H[:, 0]).sum())
    density = ch.to_volume(dens)
    endS = np.zeros(int(np.prod(ch.shape)), np.float32)
    endE = np.zeros_like(endS)
    endS[ch.absorbers] = (ch.R.T @ Fm[:, 0]) * aS
    endE[ch.absorbers] = (ch.R.T @ Fm[:, 1]) * aE
    endpoints = (endS + endE).reshape(ch.shape)
    n_seed_vox = int(np.count_nonzero(seeds))      # white-matter seed voxels
    res = {"name": bdef.name, "density": density, "endpoints": endpoints, "chain": ch.info,
           "expected_streamlines_per_seed": N / max(n_seed_vox, 1), "seed_voxels": n_seed_vox,
           "expected_streamlines": N, "solver": info}
    if N > 0:
        res["mean_length_mm"] = float(max(dens.sum() / N - 1, 0) * ch.geom.step_mm)
        res["end_balance"] = float(endS.sum() / max(endE.sum(), 1e-300))
        core, xyz, w, assign, dist = density_core(density, affine, bdef.core, n_nodes)
        res["core"] = core
        vox_ml = abs(np.linalg.det(affine[:3, :3])) / 1000
        res["volume_ml"] = float((density > 1e-2 * density.max()).sum() * vox_ml)
        if maps:
            res["profiles"] = density_profiles(xyz, w, assign, dist, maps, n_nodes)
    res["seconds"] = round(time.time() - t0, 1)
    log(f"  {bdef.name}: {N:.1f} expected streamlines from {n_seed_vox} seed voxels"
        + (f", mean length {res['mean_length_mm']:.0f} mm" if "mean_length_mm" in res else "")
        + f" ({res['seconds']} s)")
    return res


# ----------------------------------------------------------------------------- connectome
def labels_on_absorbers(chain: Chain, labels: np.ndarray, label_affine: np.ndarray, max_mm: float = 3.0) -> np.ndarray:
    """Parcel of every absorbing voxel: the label of the nearest labelled voxel of ``labels``
    (any grid in the same world space) within ``max_mm`` of the absorber's centre (0: none).
    A 2 mm grey-matter voxel often sits beside, not on, a 1 mm cortical-ribbon label."""
    from scipy import ndimage
    lab = np.asarray(labels)
    vox = np.sqrt((label_affine[:3, :3] ** 2).sum(0))
    dist, idx = ndimage.distance_transform_edt(lab == 0, sampling=vox, return_indices=True)
    ijk = np.stack(np.unravel_index(chain.absorbers, chain.shape), 1)
    world = ijk @ chain.affine[:3, :3].T + chain.affine[:3, 3]
    q = np.rint((world - label_affine[:3, 3]) @ np.linalg.inv(label_affine[:3, :3]).T).astype(int)
    ok = ((q >= 0) & (q < np.array(lab.shape))).all(1)
    out = np.zeros(len(q), np.int64)
    qq = q[ok]
    near = dist[tuple(qq.T)] <= max_mm
    src = idx[:, qq[:, 0], qq[:, 1], qq[:, 2]]
    out[np.flatnonzero(ok)[near]] = lab[tuple(src[:, near])]
    return out


def interface_seeds(chain: Chain, roles: np.ndarray) -> np.ndarray:
    """Transient voxels with a grey-matter voxel among their 26 neighbours (the GM–WM
    interface, where ACT seeds), as a mask over ``chain.wm_index``."""
    from scipy import ndimage
    gm = ndimage.binary_dilation(np.asarray(roles) == GM, structure=np.ones((3, 3, 3), bool))
    return gm.reshape(-1)[chain.wm_index]


def connectome(chain: Chain, absorber_labels: np.ndarray, n_nodes: int, seeds: np.ndarray, *, block: int = 16,
               tol: float = 1e-6, log=lambda m: None) -> tuple[np.ndarray, dict]:
    """Expected streamlines between every pair of parcels, with one streamline seeded per
    ``seeds`` voxel (its axis drawn from the FOD, its two halves walking independently):
    C = 2 Bᵀ diag(p) B(anti), B = (I − Q)⁻¹ R E the probability of ending in each parcel
    (E: absorber → parcel indicator), solved in blocks of ``block`` parcels; off the diagonal this
    counts each streamline once whichever half is drawn first. The diagonal holds streamlines with
    both ends in the same parcel."""
    t0 = time.time()
    lab = np.asarray(absorber_labels)
    keep = (lab >= 1) & (lab <= n_nodes)
    E = sparse.csr_matrix((np.ones(int(keep.sum())), (np.flatnonzero(keep), lab[keep] - 1)),
                          shape=(len(lab), n_nodes))
    RE = (chain.R @ E).tocsc()
    p = chain.launch(seeds)
    rows = np.flatnonzero(p > 0)
    anti = chain.anti()
    Bs = np.zeros((len(rows), n_nodes), np.float32)
    Ba = np.zeros((len(rows), n_nodes), np.float32)
    info = {}
    for j0 in range(0, n_nodes, block):
        J = slice(j0, min(n_nodes, j0 + block))
        r = RE[:, J].toarray()
        Bj = _solve(chain.Q, r, tol, 3000, info, dtype=np.float32)
        Bs[:, J] = Bj[rows]
        Ba[:, J] = Bj[anti[rows]]
        log(f"    parcels {J.start + 1}–{J.stop} of {n_nodes} ({time.time() - t0:.0f} s)")
    C = 2 * (Bs.T.astype(np.float64) @ (p[rows, None] * Ba))
    C = 0.5 * (C + C.T)
    C[np.diag_indices(n_nodes)] *= 0.5        # both ends in one parcel: the pair (d, −d) counted once
    n_seed = int(np.asarray(seeds, bool).sum())
    reached = float(np.trace(C) + np.triu(C, 1).sum())
    info.update({"seed_voxels": n_seed, "expected_streamlines_connecting_parcels": round(reached, 2),
                 "fraction_of_seeds_connecting": round(reached / max(n_seed, 1), 4),
                 "seconds": round(time.time() - t0, 1)})
    return C, info

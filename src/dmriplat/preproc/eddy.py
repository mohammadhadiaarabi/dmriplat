"""Eddy-current and head-motion correction (FSL eddy model, written from the paper).

Method: Andersson JLR, Sotiropoulos SN. "An integrated approach to correction for
off-resonance effects and subject movement in diffusion MR imaging." NeuroImage
125:1063-1078 (2016); outlier replacement: Andersson et al., NeuroImage 141:556-572 (2016).

Model for volume v, mapping a point x of the corrected (head) space to the acquired image:
    y = M_v x                                (rigid head motion, world mm)
    u = A⁻¹ y,   u[p] += e_v(y) + s(x)       (voxel coords; displacement along PE axis p)
    observed(u) · J = corrected(x)
e_v is the eddy-current field: linear (3 parameters) or quadratic (9) in scanner
coordinates; s is the susceptibility displacement from dmri-sdc (moves with the head);
J = (1 + ∂e/∂p)(1 + ∂s/∂p) conserves signal. Each volume is aligned to its leave-one-out
prediction (dmriplat.preproc.predict) by Levenberg–Marquardt with an analytic Jacobian.
"""

from __future__ import annotations

from ..accel import gpu_fallback
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from ..register import params_to_matrix

N_RIGID = 6


def ec_basis(y_mm: np.ndarray, centre: np.ndarray, order: str = "linear") -> np.ndarray:
    """(n, k) eddy-current basis at scanner positions y (n,3): x, y, z [, quadratic terms].

    No constant term: a uniform shift along the phase-encoding axis cannot be told apart
    from a head translation along it (testing showed the two trading off), so it is left
    to the motion parameters. (FSL eddy separates the two with an extra model,
    --dont_sep_offs_move.)
    """
    q = (np.asarray(y_mm) - centre) / 100.0  # 100 mm units keep coefficients O(1)
    cols = [q[:, 0], q[:, 1], q[:, 2]]
    if order == "quadratic":
        cols += [q[:, 0] ** 2, q[:, 1] ** 2, q[:, 2] ** 2, q[:, 0] * q[:, 1], q[:, 0] * q[:, 2],
                 q[:, 1] * q[:, 2]]
    elif order != "linear":
        raise ValueError("eddy-current model must be 'linear' or 'quadratic'")
    return np.stack(cols, axis=1)


def n_ec(order: str) -> int:
    return 3 if order == "linear" else 9


@dataclass
class VolumeParams:
    rigid: np.ndarray = field(default_factory=lambda: np.zeros(N_RIGID))  # tx,ty,tz mm; rx,ry,rz deg
    ec: np.ndarray = field(default_factory=lambda: np.zeros(3))  # voxels along PE per 100 mm
    scale: float = 1.0

    def matrix(self, centre):
        return params_to_matrix(self.rigid, centre)

    def copy(self):
        return VolumeParams(self.rigid.copy(), self.ec.copy(), float(self.scale))


@dataclass
class Geometry:
    affine: np.ndarray
    shape: tuple
    pe_axis: int
    centre: np.ndarray  # world mm (rotation centre and EC origin)
    order: str = "linear"
    susc: np.ndarray | None = None  # displacement (voxels along PE) of this series, head frame
    susc_dp: np.ndarray | None = None

    @property
    def affine_inv(self):
        return np.linalg.inv(self.affine)

    def ec_jacobian(self, ec: np.ndarray, y_mm: np.ndarray) -> np.ndarray:
        """1 + ∂e/∂p (per voxel along PE), e evaluated in scanner mm."""
        step = self.affine[:3, self.pe_axis]  # mm per voxel step along PE
        b0 = ec_basis(y_mm, self.centre, self.order)
        b1 = ec_basis(y_mm + step, self.centre, self.order)
        return 1 + (b1 - b0) @ ec


def map_points(geom: Geometry, prm: VolumeParams, x_mm: np.ndarray, susc_vals=None):
    """Corrected-space points (n,3 mm) → voxel coordinates in the acquired volume (3,n)."""
    m = prm.matrix(geom.centre)
    y = x_mm @ m[:3, :3].T + m[:3, 3]
    u = (geom.affine_inv[:3, :3] @ y.T) + geom.affine_inv[:3, 3:4]
    u[geom.pe_axis] += ec_basis(y, geom.centre, geom.order) @ prm.ec
    if susc_vals is not None:
        u[geom.pe_axis] += susc_vals
    return u, y


def resample_volume(volume: np.ndarray, geom: Geometry, prm: VolumeParams, order: int = 3,
                    jacobian: bool = True) -> np.ndarray:
    """The acquired volume brought into corrected space (on the same grid)."""
    idx = np.indices(geom.shape).reshape(3, -1).astype(float)
    x = (geom.affine[:3, :3] @ idx + geom.affine[:3, 3:4]).T
    sv = None if geom.susc is None else geom.susc.ravel()
    u, y = map_points(geom, prm, x, sv)
    val = ndimage.map_coordinates(np.asarray(volume, float), u, order=order, mode="constant", cval=0.0)
    if jacobian:
        jac = geom.ec_jacobian(prm.ec, y)
        if geom.susc_dp is not None:
            jac = jac * (1 + geom.susc_dp.ravel())
        val = val * np.clip(jac, 0, None)
    return (val * prm.scale).reshape(geom.shape)


def register_to_prediction(volume: np.ndarray, target: np.ndarray, geom: Geometry, prm: VolumeParams,
                           sample: np.ndarray, smooth_vox: float = 0.0, iterations: int = 12,
                           estimate_ec: bool = True, damping: float = 1e-3) -> tuple[VolumeParams, dict]:
    """Levenberg–Marquardt fit of motion (+ eddy currents, + intensity scale) aligning the
    acquired ``volume`` to ``target`` (its prediction in corrected space) at ``sample`` voxels."""
    vol = ndimage.gaussian_filter(np.asarray(volume, float), smooth_vox) if smooth_vox else np.asarray(volume, float)
    tgt = ndimage.gaussian_filter(np.asarray(target, float), smooth_vox) if smooth_vox else np.asarray(target, float)
    grads = [np.gradient(vol, axis=a) for a in range(3)]
    x = (geom.affine[:3, :3] @ sample.T + geom.affine[:3, 3:4]).T  # world mm of sample voxels
    t_vals = tgt[tuple(sample.T)]
    sv = None if geom.susc is None else geom.susc[tuple(sample.T)]
    sj = 1.0 if geom.susc_dp is None else (1 + geom.susc_dp[tuple(sample.T)])
    k_ec = n_ec(geom.order) if estimate_ec else 0
    a_inv = geom.affine_inv[:3, :3]

    def evaluate(p: VolumeParams, need_jac: bool):
        u, y = map_points(geom, p, x, sv)
        raw = ndimage.map_coordinates(vol, u, order=1, mode="nearest")
        jac_ec = geom.ec_jacobian(p.ec, y)
        model = raw * jac_ec * sj * p.scale
        r = model - t_vals
        if not need_jac:
            return r, None
        g = np.stack([ndimage.map_coordinates(gr, u, order=1, mode="nearest") for gr in grads])  # (3,n)
        w = jac_ec * sj * p.scale
        cols = []
        for j in range(N_RIGID):  # numerical derivative of the rigid map, analytic chain rule
            dp = p.copy()
            eps = 1e-3 if j < 3 else 1e-3  # mm / deg
            dp.rigid[j] += eps
            u2, _ = map_points(geom, dp, x, sv)
            du = (u2 - u) / eps
            cols.append(np.einsum("an,an->n", g, du) * w)
        if k_ec:
            basis = ec_basis(y, geom.centre, geom.order)
            step = geom.affine[:3, geom.pe_axis]
            dbasis = ec_basis(y + step, geom.centre, geom.order) - basis  # ∂J/∂ec
            for j in range(k_ec):
                cols.append(g[geom.pe_axis] * basis[:, j] * w + raw * dbasis[:, j] * sj * p.scale)
        cols.append(raw * jac_ec * sj)  # intensity scale
        return r, np.stack(cols, axis=1)

    def unpack(p: VolumeParams, delta):
        q = p.copy()
        q.rigid += delta[:N_RIGID]
        if k_ec:
            q.ec += delta[N_RIGID:N_RIGID + k_ec]
        q.scale += delta[-1]
        return q

    p = prm.copy()
    if len(p.ec) != n_ec(geom.order):
        p.ec = np.zeros(n_ec(geom.order))
    r, jmat = evaluate(p, True)
    cost = float(r @ r)
    start = cost
    lam = damping
    for _ in range(iterations):
        jtj = jmat.T @ jmat
        rhs = -jmat.T @ r
        diag = np.diag(jtj).copy()
        diag[diag == 0] = 1.0
        improved = False
        for _ in range(6):
            delta = np.linalg.solve(jtj + lam * np.diag(diag), rhs)
            q = unpack(p, delta)
            r_new, _ = evaluate(q, False)
            c_new = float(r_new @ r_new)
            if c_new < cost:
                p, cost, lam = q, c_new, max(lam / 3, 1e-6)
                improved = True
                break
            lam *= 4
        if not improved:
            break
        r, jmat = evaluate(p, True)
        if np.abs(delta[:N_RIGID]).max() < 1e-3 and (not k_ec or np.abs(delta[N_RIGID:-1]).max() < 1e-4):
            break
    return p, {"cost_before": start / len(t_vals), "cost_after": cost / len(t_vals)}


# ============================================================================ whole series
OUTLIER_Z = 4.0  # FSL eddy --ol_nstd default
MIN_SLICE_VOXELS = 150
MIN_SLICE_FRACTION = 0.25  # of the largest slice's brain area


@dataclass
class EddyResult:
    corrected: np.ndarray  # (X,Y,Z,N) in corrected space, outliers replaced
    params: list  # VolumeParams per volume
    bvecs: np.ndarray  # (N,3) world frame, rotated with the head
    outliers: np.ndarray  # (N, n_slices) bool
    slice_z: np.ndarray  # (N, n_slices) dropout z-score (positive = signal loss)
    history: list
    mask: np.ndarray
    drift: dict = field(default_factory=dict)


def _rotation(prm: VolumeParams, centre) -> np.ndarray:
    return params_to_matrix(prm.rigid, centre)[:3, :3]


def _mean_resampled(data, geom: Geometry, params: list, idx) -> np.ndarray:
    """Mean of volumes ``idx`` brought into corrected space (trilinear). On the GPU all volumes
    are resampled in one batch; this step took 64 % of eddy's time when done one by one."""
    from ..accel import gpu_enabled
    idx = [int(v) for v in idx]
    if gpu_enabled():
        from .eddy_torch import resample_batch
        return resample_batch(data[..., idx], geom, [params[v] for v in idx]).mean(-1)
    return np.mean([resample_volume(data[..., v], geom, params[v], order=1) for v in idx], axis=0)


def align_shells(data, geom: Geometry, params: list, is_b0, shells, mask) -> dict:
    """Rigidly align each diffusion shell, as a whole, to the b0 volumes.

    Leave-one-out predictions only tie volumes to others of the same shell, so a shell can
    drift as a block (3–4 mm in testing). FSL eddy has the same freedom and removes it in a
    separate step (post-eddy alignment of shells, PEAS). Registering a high-b mean image
    straight to the b0 fails, because the contrasts are too different (on perfectly
    aligned simulated data, b2800 → b0 'found' 15–39 mm). So shells are chained in order
    of b-value, each aligned to the previous one (b700 → b0, b1200 → b700, …), where
    contrasts are similar (spurious shifts 0.2–0.5 mm per link). Mutual information;
    the correction is folded into every volume of the shell. Returns the shift per shell
    (mm, at 80 mm from the centre).

    Second, independent anchor: b0s are usually interleaved through the scan and head
    motion is continuous in time, so a shell's offset is also the median difference
    between its volumes' motion and the b0 motion interpolated at their time points
    (volume index = acquisition order). Both estimates carry biases of a few tenths of a
    millimetre in testing; they are averaged.
    """
    from ..register import matrix_to_params, nmi, register

    b0_idx = np.flatnonzero(is_b0)
    if len(b0_idx) == 0:
        return {}
    times = np.arange(len(params))
    b0_traj = np.stack([np.interp(times, b0_idx, [params[v].rigid[k] for v in b0_idx])
                        for k in range(N_RIGID)], axis=1) if len(b0_idx) > 1 else None
    reference = _mean_resampled(data, geom, params, b0_idx)
    fixed_mask = ndimage.binary_erosion(mask, iterations=1)
    out = {}
    probe = np.array([[80, 0, 0], [0, 80, 0], [0, 0, 80], [-80, 0, 0], [0, -80, 0], [0, 0, -80]], float)
    for sh in sorted(shells, key=lambda s: s["b"]):
        idx = np.array(sh["indices"])
        if is_b0[idx[0]]:
            continue
        shell_mean = _mean_resampled(data, geom, params, idx)
        reg = register(reference, geom.affine, shell_mean, geom.affine, dof=6, fixed_mask=fixed_mask,
                       init=np.zeros(6), metric=nmi, levels=((4.0, 3.0, 40000), (2.0, 2.0, 80000)))
        delta = reg.params[:N_RIGID]  # image-based correction (reference → shell frame)
        if b0_traj is not None:
            offset = np.median(np.stack([params[v].rigid for v in idx]) - b0_traj[idx], axis=0)
            delta = 0.5 * (delta + (-offset))  # average with the temporal anchor
        c = params_to_matrix(delta, reg.centre)
        for v in idx:
            m = params[v].matrix(geom.centre) @ c
            params[v].rigid = matrix_to_params(m, geom.centre)
        p = probe + geom.centre
        moved = p @ c[:3, :3].T + c[:3, 3]
        out[f"{sh['b']:g}"] = float(np.linalg.norm(moved - p, axis=1).max())
        reference = _mean_resampled(data, geom, params, idx)
    return out


def estimate_drift(data, geom: Geometry, params: list, b0_idx, mask) -> tuple[np.ndarray, dict]:
    """Signal drift over the scan from the interleaved b0 volumes (Vos et al., NeuroImage 2017).

    Scanner signal can drift by several per cent (here up to 45 %) during a long diffusion scan.
    Each motion-corrected b0's mean brain signal is fitted with a quadratic in acquisition order
    (linear with two b0s), relative to the first b0, and every volume, b0 or diffusion-weighted,
    is divided by the curve at its time point. The same factor for all volumes keeps the
    diffusion contrast (DW / b0) intact. Per-volume intensity factors are not used for the output:
    leave-one-out predictions only compare a volume with its own shell, so a shell's level is
    unidentifiable from them; scaling each shell to its own mean and the b0s to the first b0
    halved the DW/b0 ratio on drifting data in 0.12.3.
    Returns (factor per volume to multiply the data by, report)."""
    nvol = len(params)
    b0_idx = np.asarray(b0_idx, int)
    inner = ndimage.binary_erosion(mask, iterations=2)
    if inner.sum() < 100:
        inner = mask
    if len(b0_idx) < 2:
        return np.ones(nvol), {"model": "none", "reason": "fewer than two b0 volumes: drift cannot be estimated",
                               "b0_volumes": int(len(b0_idx))}
    level = []
    for v in b0_idx:
        p = params[v].copy()
        p.scale = 1.0
        level.append(float(resample_volume(data[..., v], geom, p, order=1)[inner].mean()))
    level = np.array(level) / level[0]
    deg = 2 if len(b0_idx) >= 3 else 1
    coef = np.polyfit(b0_idx.astype(float), level, deg)
    t = np.arange(nvol, dtype=float)
    curve = np.polyval(coef, t)
    curve /= np.polyval(coef, float(b0_idx[0]))
    lo, hi = level.min(), level.max()
    curve = np.clip(curve, 0.8 * lo, 1.2 * hi)        # no wild extrapolation past the last b0
    fit_rms = float(np.sqrt(np.mean((np.polyval(coef, b0_idx.astype(float)) / np.polyval(coef, float(b0_idx[0]))
                                     - level) ** 2)))
    report = {"model": "quadratic" if deg == 2 else "linear", "b0_volumes": int(len(b0_idx)),
              "b0_level_relative_to_first": np.round(level, 4).tolist(),
              "min": round(float(curve.min()), 4), "max": round(float(curve.max()), 4),
              "relative_change": round(float(1 - curve.min() / curve.max()), 4),
              "fit_rms": round(fit_rms, 4),
              "reference": "Vos SB et al. The importance of correcting for signal drift in diffusion MRI. "
                           "Magn Reson Med 2017;77:285-299. doi:10.1002/mrm.26124"}
    return 1.0 / curve, report


def remove_ec_common_mode(params: list, bvecs: np.ndarray, is_b0, shells) -> dict:
    """Remove the part of the eddy-current parameters shared by a whole shell.

    Predictions only compare volumes within a shell, so adding the same eddy-current field
    to every volume of a shell changes nothing they can see: in testing, a shared stretch
    along the phase-encoding axis grew with b-value (0.2–0.5 voxels per 100 mm). Eddy
    currents are driven by the diffusion gradient, so within a shell each parameter is
    modelled as a linear function of the (scanner-frame) gradient direction plus a
    constant; the constant is the unidentifiable part and is removed. Returns it per shell.
    """
    out = {}
    for sh in shells:
        idx = np.array(sh["indices"])
        if is_b0[idx[0]] or len(idx) < 6:
            continue
        x = np.c_[bvecs[idx], np.ones(len(idx))]
        y = np.stack([params[v].ec for v in idx])
        coef, *_ = np.linalg.lstsq(x, y, rcond=None)
        common = coef[3]
        for v in idx:
            params[v].ec = params[v].ec - common
        out[f"{sh['b']:g}"] = np.round(common, 4).tolist()
    return out


@gpu_fallback
def correct_series(data: np.ndarray, affine: np.ndarray, bvals: np.ndarray, bvecs: np.ndarray,
                   is_b0: np.ndarray, shells: list, pe_axis: int, mask: np.ndarray,
                   susc: np.ndarray | None = None, susc_dp: np.ndarray | None = None,
                   order: str = "linear", iterations: int = 5, replace_outliers: bool = True,
                   slice_axis: int = 2, n_sample: int = 40000, seed: int = 0, log=None) -> EddyResult:
    """Iteratively align every volume to its leave-one-out prediction."""
    from .predict import prediction_operators

    data = np.asarray(data, np.float32)
    shape, nvol = data.shape[:3], data.shape[3]
    centre = (affine @ np.r_[(np.array(shape) - 1) / 2, 1])[:3]
    geom = Geometry(affine, shape, pe_axis, centre, order, susc, susc_dp)
    rng = np.random.default_rng(seed)
    region = ndimage.binary_dilation(mask, iterations=2)
    pool = np.argwhere(region)
    sample = pool[rng.choice(len(pool), min(n_sample, len(pool)), replace=False)]
    params = [VolumeParams(ec=np.zeros(n_ec(order))) for _ in range(nvol)]
    b0_idx = np.flatnonzero(is_b0)
    anchor = int(b0_idx[0]) if len(b0_idx) else 0  # corrected space = first b0's position
    n_slices = shape[slice_axis]
    outliers = np.zeros((nvol, n_slices), bool)
    slice_z = np.zeros((nvol, n_slices))
    smooth = [1.5, 1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0][:iterations] + [0.0] * max(0, iterations - 8)
    history = []
    reg_idx = np.flatnonzero(region)

    from ..accel import gpu_enabled
    gpu = gpu_enabled()
    if gpu:
        from .eddy_torch import register_batch, resample_batch
    for it in range(iterations):
        if gpu:
            corr = resample_batch(data, geom, params)
        else:
            corr = np.stack([resample_volume(data[..., v], geom, params[v], order=1)
                             for v in range(nvol)], axis=-1)
        rot_bvecs = np.stack([_rotation(params[v], centre).T @ bvecs[v] for v in range(nvol)])
        op = prediction_operators(bvals, rot_bvecs, is_b0, shells)
        flat = corr.reshape(-1, nvol)[reg_idx]  # (n_region, N)
        if it > 0 and replace_outliers and outliers.any():
            flat = flat.copy()
            pred_prev = flat @ op.T
            sl_coord = np.unravel_index(reg_idx, shape)[slice_axis]
            for v, s in zip(*np.nonzero(outliers)):
                sel = sl_coord == s
                flat[sel, v] = pred_prev[sel, v]
        pred_flat = flat @ op.T
        # dropout statistics: mean signal loss per slice inside the brain, robustly
        # standardised per shell. Slices holding only a sliver of brain are skipped: their
        # predictions are poor and they produced almost all false alarms in testing.
        in_brain = mask.ravel()[reg_idx]
        sl_coord = np.unravel_index(reg_idx, shape)[slice_axis][in_brain]
        resid = (pred_flat - corr.reshape(-1, nvol)[reg_idx])[in_brain]
        counts = np.bincount(sl_coord, minlength=n_slices)
        loss = np.stack([np.bincount(sl_coord, weights=resid[:, v], minlength=n_slices)
                         for v in range(nvol)]) / np.maximum(counts, 1)
        scale_sig = np.stack([np.bincount(sl_coord, weights=pred_flat[in_brain, v], minlength=n_slices)
                              for v in range(nvol)]) / np.maximum(counts, 1)
        rel = loss / np.maximum(scale_sig, 1e-6)
        valid_sl = counts >= max(MIN_SLICE_VOXELS, MIN_SLICE_FRACTION * counts.max())
        slice_z[:] = 0
        for sh in shells:
            idx = np.array(sh["indices"])
            vals = rel[np.ix_(idx, np.flatnonzero(valid_sl))]
            med = np.median(vals)
            mad = 1.4826 * np.median(np.abs(vals - med)) or 1e-6
            slice_z[np.ix_(idx, np.flatnonzero(valid_sl))] = (vals - med) / mad
        if it >= 1 and replace_outliers:
            outliers = slice_z > OUTLIER_Z
            outliers[is_b0] = False  # b0s are predicted from few volumes: unreliable statistic
        pred = np.zeros((int(np.prod(shape)), nvol), np.float32)
        pred[reg_idx] = pred_flat
        pred = pred.reshape(shape + (nvol,))
        # b0s are aligned to the anchor b0 itself, which defines the corrected space; aligned
        # to the mean of the other b0s they drifted as a group (0.3° in testing)
        for v in b0_idx:
            if v != anchor:
                pred[..., v] = corr[..., anchor]

        costs = []
        if gpu:  # all volumes at once (same model and optimiser, per-volume damping)
            others = [v for v in range(nvol) if v != anchor]
            new, infos = register_batch(data[..., others], pred[..., others], geom, [params[v] for v in others],
                                        sample, smooth[it], [not is_b0[v] for v in others])
            for v, prm, info in zip(others, new, infos):
                params[v] = prm
                costs.append(info["cost_after"] / max(info["cost_before"], 1e-12))
        else:
            for v in range(nvol):
                if v == anchor:
                    continue
                params[v], info = register_to_prediction(
                    data[..., v], pred[..., v], geom, params[v], sample, smooth_vox=smooth[it],
                    estimate_ec=not is_b0[v])
                costs.append(info["cost_after"] / max(info["cost_before"], 1e-12))
        ec_common = remove_ec_common_mode(params, bvecs, is_b0, shells)
        shell_shifts = align_shells(data, geom, params, is_b0, shells, mask)
        rms = float(np.sqrt(np.mean((pred_flat - corr.reshape(-1, nvol)[reg_idx]) ** 2)))
        history.append({"iteration": it + 1, "smoothing_vox": smooth[it],
                        "rms_residual": rms, "outlier_slices": int(outliers.sum()),
                        "median_cost_ratio": float(np.median(costs)) if costs else 1.0,
                        "shell_realignment_mm": shell_shifts, "ec_common_mode_removed": ec_common})
        if log:
            log(f"iteration {it + 1}/{iterations}: residual RMS {rms:.2f}, "
                f"outlier slices {int(outliers.sum())}, shell realignment "
                + ", ".join(f"b{b}: {s:.2f} mm" for b, s in shell_shifts.items()))

    # signal drift: one factor per time point from the b0s, the same for every volume
    factors, drift = estimate_drift(data, geom, params, b0_idx, mask)
    for v in range(nvol):
        params[v].scale = float(factors[v])
    if log and drift.get("model") != "none":
        log(f"signal drift over the scan: {100 * drift['relative_change']:.1f} % ({drift['model']} fit to "
            f"{drift['b0_volumes']} b0 volumes); corrected in every volume alike")
    # final: one cubic resampling per volume, outliers replaced by prediction
    final = np.stack([resample_volume(data[..., v], geom, params[v], order=3) for v in range(nvol)],
                     axis=-1).astype(np.float32)
    rot_bvecs = np.stack([_rotation(params[v], centre).T @ bvecs[v] for v in range(nvol)])
    if replace_outliers and outliers.any():
        op = prediction_operators(bvals, rot_bvecs, is_b0, shells)
        flat = final.reshape(-1, nvol)[reg_idx].copy()
        sl_coord = np.unravel_index(reg_idx, shape)[slice_axis]
        for _ in range(2):  # outliers must not feed their own replacement
            pred_flat = flat @ op.T
            for v, s in zip(*np.nonzero(outliers)):
                sel = sl_coord == s
                flat[sel, v] = pred_flat[sel, v]
        out = final.reshape(-1, nvol)
        out[reg_idx] = flat
        final = out.reshape(final.shape)
    norms = np.linalg.norm(rot_bvecs, axis=1, keepdims=True)
    rot_bvecs = np.where(norms > 0, rot_bvecs / np.maximum(norms, 1e-12), 0)
    return EddyResult(corrected=final, params=params, bvecs=rot_bvecs, outliers=outliers,
                      slice_z=slice_z, history=history, mask=mask, drift=drift)

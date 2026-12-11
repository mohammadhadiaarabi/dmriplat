"""GPU implementation of the per-volume alignment in :mod:`dmriplat.preproc.eddy`.

Same model, cost and Levenberg–Marquardt scheme as ``register_to_prediction``, run for all
volumes at once: each volume keeps its own damping and stops on its own criterion. Trilinear
sampling is ``torch.nn.functional.grid_sample`` with ``align_corners=True``, which reproduces
``scipy.ndimage.map_coordinates(order=1)`` (border clamping for ``mode="nearest"``, zero
padding for ``mode="constant"``). The derivatives of the rigid map are analytic (the NumPy
path uses finite differences, which would lose most of their digits in float32, the only
precision Apple GPUs offer); the eddy-current and scale derivatives are those of the NumPy
path.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

from ..accel import to_numpy
from .eddy import N_RIGID, Geometry, VolumeParams, n_ec


def _torch():
    import torch
    return torch


def _rot(r_deg):
    """(V,3) degrees → R (V,3,3) = Rz Ry Rx, and dR/dθ (V,3,3,3) per radian (θ = rx, ry, rz)."""
    torch = _torch()
    r = r_deg * (math.pi / 180)
    cx, sx, cy, sy, cz, sz = (torch.cos(r[:, 0]), torch.sin(r[:, 0]), torch.cos(r[:, 1]),
                              torch.sin(r[:, 1]), torch.cos(r[:, 2]), torch.sin(r[:, 2]))
    z, o = torch.zeros_like(cx), torch.ones_like(cx)
    mx = torch.stack([torch.stack([o, z, z], -1), torch.stack([z, cx, -sx], -1), torch.stack([z, sx, cx], -1)], -2)
    my = torch.stack([torch.stack([cy, z, sy], -1), torch.stack([z, o, z], -1), torch.stack([-sy, z, cy], -1)], -2)
    mz = torch.stack([torch.stack([cz, -sz, z], -1), torch.stack([sz, cz, z], -1), torch.stack([z, z, o], -1)], -2)
    dmx = torch.stack([torch.stack([z, z, z], -1), torch.stack([z, -sx, -cx], -1), torch.stack([z, cx, -sx], -1)], -2)
    dmy = torch.stack([torch.stack([-sy, z, cy], -1), torch.stack([z, z, z], -1), torch.stack([-cy, z, -sy], -1)], -2)
    dmz = torch.stack([torch.stack([-sz, -cz, z], -1), torch.stack([cz, -sz, z], -1), torch.stack([z, z, z], -1)], -2)
    R = mz @ my @ mx
    dR = torch.stack([mz @ my @ dmx, mz @ dmy @ mx, dmz @ my @ mx], 1)
    return R, dR


def _basis(y, centre, order):
    """ec_basis for y (..., n, 3) → (..., n, k)."""
    torch = _torch()
    q = (y - centre) / 100.0
    cols = [q[..., 0], q[..., 1], q[..., 2]]
    if order == "quadratic":
        cols += [q[..., 0] ** 2, q[..., 1] ** 2, q[..., 2] ** 2, q[..., 0] * q[..., 1], q[..., 0] * q[..., 2],
                 q[..., 1] * q[..., 2]]
    return torch.stack(cols, -1)


def _basis_dir(y, dy, centre, order):
    """Directional derivative of ec_basis at y along dy (both (..., n, 3)) → (..., n, k)."""
    torch = _torch()
    q = (y - centre) / 100.0
    dq = dy / 100.0
    cols = [dq[..., 0], dq[..., 1], dq[..., 2]]
    if order == "quadratic":
        cols += [2 * q[..., 0] * dq[..., 0], 2 * q[..., 1] * dq[..., 1], 2 * q[..., 2] * dq[..., 2],
                 q[..., 0] * dq[..., 1] + dq[..., 0] * q[..., 1], q[..., 0] * dq[..., 2] + dq[..., 0] * q[..., 2],
                 q[..., 1] * dq[..., 2] + dq[..., 1] * q[..., 2]]
    return torch.stack(cols, -1)


class _Ctx:
    """Geometry constants as tensors."""

    def __init__(self, geom: Geometry, dev):
        torch = _torch()
        f = lambda a: torch.as_tensor(np.asarray(a, np.float64), dtype=torch.float32, device=dev)  # noqa: E731
        ainv = geom.affine_inv
        self.ainv3, self.ainv_t = f(ainv[:3, :3]), f(ainv[:3, 3])
        self.centre = f(geom.centre)
        self.step = f(geom.affine[:3, geom.pe_axis])
        self.pe = geom.pe_axis
        self.order = geom.order
        self.shape = geom.shape
        self.k = n_ec(geom.order)


def _map(ctx: _Ctx, rigid, ec, x, susc):
    """x (n,3) mm → u (V,n,3) voxel coords, y (V,n,3) scanner mm, R, dR, basis(y)."""
    R, dR = _rot(rigid[:, 3:6])
    xc = x - ctx.centre
    y = xc[None] @ R.transpose(1, 2) + ctx.centre + rigid[:, None, :3]
    u = y @ ctx.ainv3.T + ctx.ainv_t
    b = _basis(y, ctx.centre, ctx.order)
    shift = (b * ec[:, None, :]).sum(-1)
    if susc is not None:
        shift = shift + susc
    u = u.clone()
    u[..., ctx.pe] = u[..., ctx.pe] + shift
    return u, y, R, dR, b


def _grid(u, shape):
    """voxel coords (V,n,3) → grid_sample grid (V,1,1,n,3) in (z,y,x) normalised order."""
    torch = _torch()
    sz = torch.tensor([s - 1 for s in shape], dtype=u.dtype, device=u.device)
    g = 2 * u / sz - 1
    return g.flip(-1)[:, None, None]


def _sample(vols, u, shape, padding):
    """vols (V,C,X,Y,Z), u (V,n,3) → (V,C,n)."""
    torch = _torch()
    out = torch.nn.functional.grid_sample(vols, _grid(u, shape), mode="bilinear",
                                          padding_mode=padding, align_corners=True)
    return out[:, :, 0, 0, :]


def register_batch(volumes, targets, geom: Geometry, params: list, sample: np.ndarray, smooth_vox: float,
                   estimate_ec, iterations: int = 12, damping: float = 1e-3, chunk: int = 12):
    """Batched ``register_to_prediction``: volumes/targets (X,Y,Z,V) NumPy; returns
    (new params list, list of info dicts). ``estimate_ec`` is a bool per volume."""
    torch = _torch()
    from ..accel import device
    dev = device()
    ctx = _Ctx(geom, dev)
    V = volumes.shape[-1]
    x = torch.as_tensor(np.asarray(geom.affine[:3, :3] @ sample.T + geom.affine[:3, 3:4], np.float64).T,
                        dtype=torch.float32, device=dev)
    sidx = tuple(sample.T)
    susc = None if geom.susc is None else torch.as_tensor(geom.susc[sidx], dtype=torch.float32, device=dev)
    sj = (torch.ones(len(sample), device=dev) if geom.susc_dp is None else
          torch.as_tensor(1 + geom.susc_dp[sidx], dtype=torch.float32, device=dev))
    out_params, infos = list(params), [None] * V
    for c0 in range(0, V, chunk):
        idx = list(range(c0, min(V, c0 + chunk)))
        stack, tv = [], []
        for v in idx:
            vol = np.asarray(volumes[..., v], float)
            tgt = np.asarray(targets[..., v], float)
            if smooth_vox:
                vol = ndimage.gaussian_filter(vol, smooth_vox)
                tgt = ndimage.gaussian_filter(tgt, smooth_vox)
            stack.append(np.stack([vol] + [np.gradient(vol, axis=a) for a in range(3)]))
            tv.append(tgt[sidx])
        vols = torch.as_tensor(np.stack(stack), dtype=torch.float32, device=dev)          # (B,4,X,Y,Z)
        t_vals = torch.as_tensor(np.stack(tv), dtype=torch.float32, device=dev)            # (B,n)
        B = len(idx)
        rigid = torch.as_tensor(np.stack([params[v].rigid for v in idx]), dtype=torch.float32, device=dev)
        ec = torch.as_tensor(np.stack([params[v].ec if len(params[v].ec) == ctx.k else np.zeros(ctx.k)
                                       for v in idx]), dtype=torch.float32, device=dev)
        scale = torch.as_tensor([params[v].scale for v in idx], dtype=torch.float32, device=dev)
        use_ec = torch.as_tensor([bool(estimate_ec[v]) for v in idx], device=dev)
        P = N_RIGID + ctx.k + 1

        def evaluate(rigid, ec, scale, need_jac):
            u, y, R, dR, b = _map(ctx, rigid, ec, x, susc)
            s = _sample(vols if need_jac else vols[:, :1], u, ctx.shape, "border")       # (B,C,n)
            raw = s[:, 0]
            b1 = _basis(y + ctx.step, ctx.centre, ctx.order)
            dbasis = b1 - b
            jac_ec = 1 + (dbasis * ec[:, None, :]).sum(-1)
            r = raw * jac_ec * sj * scale[:, None] - t_vals
            if not need_jac:
                return r, None
            g = s[:, 1:4].transpose(1, 2)                                                   # (B,n,3)
            w = jac_ec * sj * scale[:, None]
            cols = []
            xc = x - ctx.centre
            for j in range(N_RIGID):
                if j < 3:
                    dy = torch.zeros_like(y)
                    dy[..., j] = 1.0
                else:
                    dy = (xc[None] @ dR[:, j - 3].transpose(1, 2)) * (math.pi / 180)          # per degree
                du = dy @ ctx.ainv3.T
                du = du.clone()
                du[..., ctx.pe] = du[..., ctx.pe] + (_basis_dir(y, dy, ctx.centre, ctx.order) * ec[:, None, :]).sum(-1)
                cols.append((g * du).sum(-1) * w)
            for j in range(ctx.k):
                col = g[..., ctx.pe] * b[..., j] * w + raw * dbasis[..., j] * sj * scale[:, None]
                cols.append(torch.where(use_ec[:, None], col, torch.zeros_like(col)))
            cols.append(raw * jac_ec * sj)
            return r, torch.stack(cols, -1)                                                 # (B,n,P)

        r, jm = evaluate(rigid, ec, scale, True)
        cost = (r * r).sum(1)
        start = cost.clone()
        lam = torch.full((B,), damping, device=dev)
        active = torch.ones(B, dtype=torch.bool, device=dev)
        eye = torch.eye(P, device=dev)
        for _ in range(iterations):
            if not bool(active.any()):
                break
            jtj = jm.transpose(1, 2) @ jm                                                   # (B,P,P)
            rhs = -(jm.transpose(1, 2) @ r[..., None])[..., 0]
            diag = torch.diagonal(jtj, dim1=1, dim2=2).clone()
            diag = torch.where(diag == 0, torch.ones_like(diag), diag)
            improved = torch.zeros(B, dtype=torch.bool, device=dev)
            searching = active.clone()
            delta_acc = torch.zeros(B, P, device=dev)
            for _t in range(6):
                if not bool(searching.any()):
                    break
                a_mat = jtj + lam[:, None, None] * diag[:, None, :] * eye
                delta = torch.linalg.solve(a_mat, rhs[..., None])[..., 0]
                delta = torch.where(use_ec[:, None] | (torch.arange(P, device=dev) < N_RIGID)
                                    | (torch.arange(P, device=dev) == P - 1), delta, torch.zeros_like(delta))
                q_r, q_e, q_s = rigid + delta[:, :N_RIGID], ec + delta[:, N_RIGID:N_RIGID + ctx.k], scale + delta[:, -1]
                r_new, _ = evaluate(q_r, q_e, q_s, False)
                c_new = (r_new * r_new).sum(1)
                ok = searching & (c_new < cost)
                rigid = torch.where(ok[:, None], q_r, rigid)
                ec = torch.where(ok[:, None], q_e, ec)
                scale = torch.where(ok, q_s, scale)
                cost = torch.where(ok, c_new, cost)
                delta_acc = torch.where(ok[:, None], delta, delta_acc)
                lam = torch.where(ok, torch.clamp(lam / 3, min=1e-6), torch.where(searching, lam * 4, lam))
                improved |= ok
                searching &= ~ok
            active &= improved
            small = (delta_acc[:, :N_RIGID].abs().amax(1) < 1e-3) & (
                ~use_ec | (delta_acc[:, N_RIGID:-1].abs().amax(1) < 1e-4))
            active &= ~small
            if bool(active.any()):
                r, jm = evaluate(rigid, ec, scale, True)
        n = len(sample)
        for i, v in enumerate(idx):
            out_params[v] = VolumeParams(rigid=to_numpy(rigid[i]).astype(np.float64), ec=to_numpy(ec[i]).astype(np.float64),
                                         scale=float(scale[i]))
            infos[v] = {"cost_before": float(start[i]) / n, "cost_after": float(cost[i]) / n}
    return out_params, infos


def resample_batch(data, geom: Geometry, params: list, jacobian: bool = True, chunk: int = 12) -> np.ndarray:
    """``resample_volume(order=1)`` for every volume of data (X,Y,Z,V) → (X,Y,Z,V) float32."""
    torch = _torch()
    from ..accel import device
    dev = device()
    ctx = _Ctx(geom, dev)
    shape = geom.shape
    idx = np.indices(shape).reshape(3, -1).astype(np.float64)
    x = torch.as_tensor((geom.affine[:3, :3] @ idx + geom.affine[:3, 3:4]).T, dtype=torch.float32, device=dev)
    susc = None if geom.susc is None else torch.as_tensor(geom.susc.ravel(), dtype=torch.float32, device=dev)
    sdp = None if geom.susc_dp is None else torch.as_tensor(1 + geom.susc_dp.ravel(), dtype=torch.float32, device=dev)
    V = data.shape[-1]
    out = np.empty(shape + (V,), np.float32)
    for c0 in range(0, V, chunk):
        vv = list(range(c0, min(V, c0 + chunk)))
        vols = torch.as_tensor(np.moveaxis(np.asarray(data[..., vv], np.float32), -1, 0)[:, None], device=dev)
        rigid = torch.as_tensor(np.stack([params[v].rigid for v in vv]), dtype=torch.float32, device=dev)
        ec = torch.as_tensor(np.stack([params[v].ec if len(params[v].ec) == ctx.k else np.zeros(ctx.k) for v in vv]),
                             dtype=torch.float32, device=dev)
        scale = torch.as_tensor([params[v].scale for v in vv], dtype=torch.float32, device=dev)
        u, y, *_rest, b = _map(ctx, rigid, ec, x, susc)
        val = _sample(vols, u, shape, "zeros")[:, 0]
        if jacobian:
            jac = 1 + ((_basis(y + ctx.step, ctx.centre, ctx.order) - b) * ec[:, None, :]).sum(-1)
            if sdp is not None:
                jac = jac * sdp
            val = val * torch.clamp(jac, min=0)
        val = val * scale[:, None]
        out[..., c0:c0 + len(vv)] = np.moveaxis(val.reshape(len(vv), *shape).cpu().numpy(), 0, -1)
    return out

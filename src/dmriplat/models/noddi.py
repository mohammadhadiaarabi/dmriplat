"""NODDI: neurite orientation dispersion and density imaging (Zhang et al., NeuroImage 2012).

Three compartments, signal normalised by S0:

    A = (1 − f_iso) [ v_ic A_ic(κ) + (1 − v_ic) A_ec(κ, v_ic) ] + f_iso A_iso

* intra-cellular: sticks (d∥ = 1.7e-3 mm²/s, zero radial diffusivity) with a Watson
  distribution of orientations (concentration κ) around the principal direction μ;
* extra-cellular: hindered, cylindrically symmetric tensor averaged over the same Watson
  distribution, with the tortuosity model d⊥ = d∥ (1 − v_ic);
* isotropic: free water, d_iso = 3.0e-3 mm²/s.

Outputs NDI (= v_ic, "ICVF"), ODI = (2/π) arctan(1/κ), and FISO.

Fitting follows the spirit of the linearised approaches (AMICO, Daducci et al., NeuroImage
2015): μ is fixed to the principal eigenvector of the tensor, the intra-cellular signal is
tabulated once over (κ, angle to μ) for each shell, and every voxel is fitted by an
exhaustive search over (ODI, v_ic) with f_iso solved in closed form (least squares, clipped to
[0, 1]) at each grid point, then a finer search around the best point. The Watson integrals
are computed by quadrature on a dense sphere. Needs ≥ 2 non-zero shells.
"""

from __future__ import annotations

from ..accel import gpu_fallback
from dataclasses import dataclass

import numpy as np

D_PAR = 1.7e-3
D_ISO = 3.0e-3


def kappa_from_odi(odi):
    return 1.0 / np.tan(np.asarray(odi, float) * np.pi / 2)


def odi_from_kappa(kappa):
    return 2 / np.pi * np.arctan(1 / np.asarray(kappa, float))


def _sphere(n=20000):
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    r = np.sqrt(1 - z * z)
    phi = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], -1)


@dataclass
class WatsonTables:
    kappas: np.ndarray       # (K,)
    cos_grid: np.ndarray     # (C,) |cos θ| from 0 to 1
    shells: np.ndarray       # (B,) b-values
    ic: np.ndarray           # (K, B, C) intra-cellular attenuation
    tau: np.ndarray          # (K,) ⟨(n·μ)²⟩ under Watson(κ)

    @classmethod
    def build(cls, shells, kappas, n_cos=101, d_par=D_PAR, n_sphere=20000):
        pts = _sphere(n_sphere)
        nz = pts[:, 2]
        cos_grid = np.linspace(0, 1, n_cos)
        sin_grid = np.sqrt(1 - cos_grid ** 2)
        g = np.stack([sin_grid, np.zeros_like(cos_grid), cos_grid], -1)          # gradients at angle θ to μ = z
        proj2 = (g @ pts.T) ** 2                                                  # (C, P)
        kap = np.asarray(kappas, float)
        logw = kap[:, None] * (nz[None] ** 2 - 1)                                 # stable: max at |nz| = 1
        w = np.exp(logw)
        w /= w.sum(1, keepdims=True)                                              # (K, P)
        tau = w @ nz ** 2
        ic = np.stack([w @ np.exp(-b * d_par * proj2).T for b in shells], 1)      # (K, B, C)
        return cls(kappas=kap, cos_grid=cos_grid, shells=np.asarray(shells, float), ic=ic, tau=tau)

    def ic_signal(self, cos_abs, shell_index):
        """(N, M) |cos θ| and per-measurement shell index → (K, N, M)."""
        pos = cos_abs * (len(self.cos_grid) - 1)
        i0 = np.clip(np.floor(pos).astype(int), 0, len(self.cos_grid) - 2)
        t = pos - i0
        tab = self.ic[:, shell_index, :]                                          # (K, M, C)
        m = np.arange(cos_abs.shape[1])
        lo = tab[:, m[None, :], i0]                                               # (K, N, M)
        hi = tab[:, m[None, :], i0 + 1]
        return lo * (1 - t) + hi * t


@dataclass
class NoddiFit:
    ndi: np.ndarray
    odi: np.ndarray
    fiso: np.ndarray
    residual: np.ndarray   # RMS of the attenuation residual


def _predict_parts(tables, cos2, b, kidx, v):
    """IC (K,N,M) given; EC for v (V,) → (K,V,N,M) attenuation pieces."""
    tau = tables.tau[kidx][:, None, None, None]                                   # (K,1,1,1)
    dperp = D_PAR * (1 - v)[None, :, None, None]
    d_along = dperp + (D_PAR - dperp) * tau
    d_across = dperp + (D_PAR - dperp) * (1 - tau) / 2
    deff = d_along * cos2[None, None] + d_across * (1 - cos2[None, None])
    return np.exp(-b[None, None, None, :] * deff)


@gpu_fallback
def fit_noddi(signals, bvals, bvecs, s0, mu, *, odi_grid=np.linspace(0.02, 0.98, 25), v_grid=np.linspace(0.0, 1.0, 21),
              chunk: int = 400, refine: bool = True, tables: WatsonTables | None = None) -> NoddiFit:
    """signals (N,M) incl. b≈0 volumes; s0 (N,); mu (N,3) unit principal directions (world)."""
    b = np.asarray(bvals, float)
    g = np.asarray(bvecs, float)
    dw = b > 50
    shells = np.unique(np.round(b[dw], -2))
    if len(shells) < 2:
        raise ValueError("NODDI needs at least two non-zero b-value shells")
    shell_of = np.where(dw, np.searchsorted(shells, np.round(b, -2)), 0)
    # finer κ table than the search grid, for the refinement pass
    odi_all = np.unique(np.r_[odi_grid, np.linspace(0.01, 0.99, 99)])
    kappas = kappa_from_odi(odi_all)
    if tables is None:
        tables = WatsonTables.build(shells, kappas)
    s = np.asarray(signals, np.float64)
    a = s / np.maximum(np.asarray(s0, float), 1e-6)[:, None]
    a_iso = np.exp(-b * D_ISO)
    n = len(s)
    from ..accel import gpu_enabled
    if gpu_enabled():
        return _undefined_tissue(_fit_noddi_torch(a, b, g, mu, tables, odi_all, np.asarray(odi_grid, float),
                                                  np.asarray(v_grid, float), shell_of, refine))
    out = {k: np.zeros(n) for k in ("ndi", "odi", "fiso", "res")}

    def search(sl, ic_all, cos2, odis, vs, kidx_of):
        """odis (Q,) & vs (V,) grids (shared by the chunk) → best per voxel."""
        kidx = kidx_of(odis)
        ic = ic_all[kidx]                                                         # (Q,N,M)
        ic = np.where(dw[None, None], ic, 1.0)
        ec = _predict_parts(tables, cos2, b, kidx, vs)                            # (Q,V,N,M)
        B = vs[None, :, None, None] * ic[:, None] + (1 - vs)[None, :, None, None] * ec
        am = a[sl][None, None]
        d1 = a_iso[None, None, None] - B
        f = np.clip(((am - B) * d1).sum(-1) / np.maximum((d1 ** 2).sum(-1), 1e-12), 0, 1)
        pred = B + f[..., None] * d1
        r = ((am - pred) ** 2).mean(-1)                                           # (Q,V,N)
        q, vv = np.unravel_index(r.reshape(-1, r.shape[-1]).argmin(0), r.shape[:2])
        nn = np.arange(r.shape[-1])
        return odi_all[kidx][q], vs[vv], f[q, vv, nn], np.sqrt(r[q, vv, nn])

    def kidx_of(odis):  # nearest tabulated ODI
        return np.abs(odi_all[None] - np.asarray(odis, float)[..., None]).argmin(-1)
    gu = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
    for st in range(0, n, chunk):
        sl = slice(st, min(n, st + chunk))
        mu_c = np.asarray(mu[sl], float)
        mu_c = mu_c / np.maximum(np.linalg.norm(mu_c, axis=1, keepdims=True), 1e-9)
        cos_abs = np.abs(mu_c @ gu.T)
        cos2 = cos_abs ** 2
        ic_all = tables.ic_signal(cos_abs, shell_of)                              # (K,N,M)
        o, v, f, r = search(sl, ic_all, cos2, np.asarray(odi_grid, float), np.asarray(v_grid, float), kidx_of)
        if refine:
            # per-voxel refinement on a local 7×7 grid (ODI step 0.01, v step 0.0167)
            best = (o.copy(), v.copy(), f.copy(), r.copy())
            for do in np.arange(-3, 4) * 0.01:
                kidx = kidx_of(np.clip(o + do, 0.01, 0.99))
                oo = odi_all[kidx]
                ic = np.where(dw[None], ic_all[kidx, np.arange(len(oo))], 1.0)     # (N,M)
                for dv in np.arange(-3, 4) * (1 / 60):
                    vv = np.clip(v + dv, 0, 1)
                    tau = tables.tau[kidx]
                    dperp = D_PAR * (1 - vv)
                    da = dperp + (D_PAR - dperp) * tau
                    dc = dperp + (D_PAR - dperp) * (1 - tau) / 2
                    ec = np.exp(-b[None] * (da[:, None] * cos2 + dc[:, None] * (1 - cos2)))
                    B = vv[:, None] * ic + (1 - vv)[:, None] * ec
                    d1 = a_iso[None] - B
                    am = a[sl]
                    ff = np.clip(((am - B) * d1).sum(-1) / np.maximum((d1 ** 2).sum(-1), 1e-12), 0, 1)
                    rr = np.sqrt(((am - B - ff[:, None] * d1) ** 2).mean(-1))
                    better = rr < best[3]
                    for arr, new in zip(best, (oo, vv, ff, rr)):
                        arr[better] = new[better]
            o, v, f, r = best
        out["odi"][sl], out["ndi"][sl], out["fiso"][sl], out["res"][sl] = o, v, f, r
    return _undefined_tissue(NoddiFit(ndi=out["ndi"], odi=out["odi"], fiso=out["fiso"], residual=out["res"]))


FISO_PURE = 0.99


def _undefined_tissue(fit: NoddiFit) -> NoddiFit:
    """Pure CSF (FISO >= 0.99): the tissue compartment has no weight, so NDI and ODI are not
    determined by the data (every value fits equally well) and are reported as 0, not as an
    arbitrary grid point."""
    pure = fit.fiso >= FISO_PURE
    fit.ndi = np.where(pure, 0.0, fit.ndi)
    fit.odi = np.where(pure, 0.0, fit.odi)
    return fit


def _fit_noddi_torch(a, b, g, mu, tables, odi_all, odi_grid, v_grid, shell_of, refine, chunk: int = 512):
    """GPU version of the search in :func:`fit_noddi` (same grids and refinement, float32)."""
    import torch
    from ..accel import as_tensor, to_numpy
    dw = as_tensor(b > 50).bool()
    bt = as_tensor(b)
    a_iso = torch.exp(-bt * D_ISO)
    ic_tab = as_tensor(tables.ic)                                                  # (K, B, C)
    tau_all = as_tensor(tables.tau)
    odi_all_t = as_tensor(odi_all)
    n_cos = ic_tab.shape[-1]
    sh = torch.as_tensor(shell_of, device=ic_tab.device, dtype=torch.long)
    gu = as_tensor(g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9))
    kidx_of = lambda o: torch.argmin(torch.abs(odi_all_t[None] - o[..., None]), dim=-1)  # noqa: E731
    out = {k: np.zeros(len(a)) for k in ("ndi", "odi", "fiso", "res")}

    def ec_signal(tau, vv, cos2):  # tau, vv broadcastable to (..., N, 1); cos2 (N, M)
        dperp = D_PAR * (1 - vv)
        da = dperp + (D_PAR - dperp) * tau
        dc = dperp + (D_PAR - dperp) * (1 - tau) / 2
        return torch.exp(-bt * (da * cos2 + dc * (1 - cos2)))

    def fit_f(am, B):
        d1 = a_iso - B
        f = torch.clamp(((am - B) * d1).sum(-1) / torch.clamp((d1 ** 2).sum(-1), min=1e-12), 0, 1)
        r = ((am - B - f[..., None] * d1) ** 2).mean(-1)
        return f, r

    for st in range(0, len(a), chunk):
        am = as_tensor(a[st:st + chunk])
        m = as_tensor(mu[st:st + chunk])
        m = m / torch.clamp(torch.linalg.norm(m, dim=1, keepdim=True), min=1e-9)
        cos_abs = torch.abs(m @ gu.T)                                             # (N, M)
        cos2 = cos_abs ** 2
        pos = cos_abs * (n_cos - 1)
        i0 = torch.clamp(torch.floor(pos).long(), 0, n_cos - 2)
        t = pos - i0
        tab = ic_tab[:, sh, :]                                                     # (K, M, C)
        mi = torch.arange(cos_abs.shape[1], device=am.device)[None, :].expand_as(i0)
        ic_all = tab[:, mi, i0] * (1 - t) + tab[:, mi, i0 + 1] * t                 # (K, N, M)
        ic_all = torch.where(dw, ic_all, torch.ones_like(ic_all))
        # coarse search: Q ODIs × V NDIs
        kq = kidx_of(as_tensor(odi_grid))
        vs = as_tensor(v_grid)
        ic = ic_all[kq]                                                            # (Q, N, M)
        ec = ec_signal(tau_all[kq][:, None, None, None], vs[None, :, None, None], cos2[None, None])
        B = vs[None, :, None, None] * ic[:, None] + (1 - vs)[None, :, None, None] * ec   # (Q, V, N, M)
        f, r = fit_f(am[None, None], B)                                            # (Q, V, N)
        flat = r.reshape(-1, r.shape[-1]).argmin(0)
        q, vv_i = flat // r.shape[1], flat % r.shape[1]
        nn = torch.arange(r.shape[-1], device=am.device)
        o, v, fb, rb = odi_all_t[kq][q], vs[vv_i], f[q, vv_i, nn], torch.sqrt(r[q, vv_i, nn])
        if refine:  # fixed 7×7 neighbourhood around the coarse optimum, as in the NumPy path
            o0, v0 = o.clone(), v.clone()
            for do in np.arange(-3, 4) * 0.01:
                kidx = kidx_of(torch.clamp(o0 + float(do), 0.01, 0.99))
                oo = odi_all_t[kidx]
                ic1 = ic_all[kidx, nn]                                             # (N, M)
                tau = tau_all[kidx][:, None]
                for dv in np.arange(-3, 4) * (1 / 60):
                    vv = torch.clamp(v0 + float(dv), 0, 1)
                    B1 = vv[:, None] * ic1 + (1 - vv)[:, None] * ec_signal(tau, vv[:, None], cos2)
                    ff, rr = fit_f(am, B1)
                    rr = torch.sqrt(rr)
                    better = rr < rb
                    o = torch.where(better, oo, o)
                    v = torch.where(better, vv, v)
                    fb = torch.where(better, ff, fb)
                    rb = torch.where(better, rr, rb)
        sl = slice(st, st + chunk)
        out["odi"][sl], out["ndi"][sl], out["fiso"][sl], out["res"][sl] = (to_numpy(x) for x in (o, v, fb, rb))
    return NoddiFit(ndi=out["ndi"], odi=out["odi"], fiso=out["fiso"], residual=out["res"])


def simulate(bvals, bvecs, mu, ndi, odi, fiso, tables: WatsonTables | None = None) -> np.ndarray:
    """Noise-free attenuation for one voxel (testing and documentation)."""
    b = np.asarray(bvals, float)
    dw = b > 50
    shells = np.unique(np.round(b[dw], -2))
    k = float(kappa_from_odi(odi))
    if tables is None:
        tables = WatsonTables.build(shells, [k], n_cos=401)
    shell_of = np.where(dw, np.searchsorted(shells, np.round(b, -2)), 0)
    g = np.asarray(bvecs, float)
    g = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
    cos_abs = np.abs(g @ (np.asarray(mu, float) / np.linalg.norm(mu)))[None]
    ic = np.where(dw, tables.ic_signal(cos_abs, shell_of)[0, 0], 1.0)
    ec = _predict_parts(tables, cos_abs ** 2, b, np.array([0]), np.array([ndi]))[0, 0, 0]
    return (1 - fiso) * (ndi * ic + (1 - ndi) * ec) + fiso * np.exp(-b * D_ISO)

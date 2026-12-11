"""Unsupervised estimation of white-matter, grey-matter and CSF response functions.

Follows the approach of Dhollander T, Mito R, Raffelt D, Connelly A. "Improved white matter
response function estimation for 3-tissue constrained spherical deconvolution." Proc ISMRM
27:555 (2019), and Dhollander, Raffelt, Connelly, ISMRM workshop 2016 — written from the
descriptions, so details differ from MRtrix's ``dwi2response dhollander``:

1. Brain mask eroded by 3 voxels; voxels whose mean signal per shell is not positive and
   strictly decreasing with b are discarded.
2. Signal decay metric SDM = ln(mean b0 / mean signal at the highest shell): CSF decays
   fastest. Crude split: FA > 0.2 is white matter; the rest is split into GM and CSF at
   the Otsu threshold of SDM.
3. Refinement: WM keeps voxels below the CSF threshold; GM and CSF drop SDM outliers
   (beyond 1.5 interquartile ranges).
4. CSF response: the 10 % of refined CSF with highest SDM. GM response: the 2 % of refined
   GM with SDM closest to its median. Both isotropic: h₀ = √(4π) × mean signal per shell.
5. Single-fibre WM: Tournier JD, Calamante F, Connelly A. NMR Biomed 26:1775-1786 (2013)
   iteration on the highest shell — fit CSD with the current response, score voxels by
   √p₁ (1 − p₂/p₁)² (p₁, p₂ the two largest FOD peaks), keep the best 0.5 % of refined WM,
   re-estimate, until the selection stops changing. The WM response for every shell is
   then the rotationally symmetric fit to those voxels' signals about their peak
   direction (zonal SH up to lmax 8, limited by each shell's directions).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from ..gradcheck import otsu_threshold
from .csd import Response, fit_csd, find_peaks, shell_index
from .dti import fit_tensor
from .sh import lmax_from_n, zonal_basis


@dataclass
class ResponseEstimate:
    wm: Response
    gm: Response
    csf: Response
    labels: np.ndarray      # 0 none, 1 single-fibre WM, 2 GM, 3 CSF (voxels used)
    report: dict


def _iqr_keep(v: np.ndarray) -> np.ndarray:
    q1, q3 = np.percentile(v, [25, 75])
    return (v >= q1 - 1.5 * (q3 - q1)) & (v <= q3 + 1.5 * (q3 - q1))


def wm_response_from_voxels(y: np.ndarray, dirs: np.ndarray, bvals, bvecs, lmax: int = 8) -> Response:
    """Rotationally symmetric fit per shell: y (n_vox, n_vol), dirs (n_vox, 3) fibre axes."""
    shell_b, sidx = shell_index(bvals)
    g = np.asarray(bvecs, float)
    rows = []
    width = lmax // 2 + 1
    for s, b in enumerate(shell_b):
        vols = np.flatnonzero(sidx == s)
        if b == 0:
            rows.append(np.r_[np.sqrt(4 * np.pi) * y[:, vols].mean(), np.zeros(width - 1)])
            continue
        lm = min(lmax, lmax_from_n(len(vols)))
        cosang = (dirs @ g[vols].T).reshape(-1)
        z = zonal_basis(cosang, lm)
        h, *_ = np.linalg.lstsq(z, y[:, vols].reshape(-1), rcond=None)
        rows.append(np.r_[h, np.zeros(width - len(h))])
    return Response(shells=shell_b, coefs=np.array(rows))


def _iso_response(y: np.ndarray, bvals) -> Response:
    shell_b, sidx = shell_index(bvals)
    return Response(shells=shell_b, coefs=np.array(
        [[np.sqrt(4 * np.pi) * y[:, sidx == s].mean()] for s in range(len(shell_b))]))


def tournier_single_fibre(y: np.ndarray, bvals, bvecs, init_dirs: np.ndarray, init_score: np.ndarray,
                          n_select: int, max_iter: int = 10, iter_voxels: int | None = None, log=lambda m: None):
    """Tournier 2013 iteration on the highest shell. Returns (selected indices, peak dirs, history).

    As in MRtrix3's ``dwi2response tournier`` (option ``-iter_voxels``, default 10 × the number
    selected), the first pass scores every candidate and later passes re-fit only the best
    ``iter_voxels`` of them: the selection is the same, the cost no longer grows with the brain
    size (MPI LEMON, 113 k candidates: 7 min per pass before)."""
    shell_b, sidx = shell_index(bvals)
    top = int(np.argmax(shell_b))
    vols = np.flatnonzero(sidx == top)
    ys, b1, g1 = y[:, vols], np.asarray(bvals)[vols], np.asarray(bvecs)[vols]
    lmax = min(8, lmax_from_n(len(vols)))
    sel = np.argsort(-init_score)[:n_select]
    dirs = init_dirs.copy()
    history = []
    pool = np.arange(len(ys))                      # candidates re-fitted in this pass
    keep = max(iter_voxels or 10 * n_select, n_select)
    for it in range(max_iter):
        resp = wm_response_from_voxels(ys[sel], dirs[sel], b1, g1, lmax)
        fit = fit_csd(ys[pool][:, None, None, :], b1, g1, np.ones((len(pool), 1, 1), bool),
                      {"wm": resp}, lmax=lmax)
        pv, pa = find_peaks(fit.wm_fod()[:, 0, 0], lmax, n_peaks=2, rel_threshold=0.0)
        p1 = np.nan_to_num(pa[:, 0], nan=0.0)
        p2 = np.nan_to_num(pa[:, 1], nan=0.0)
        score = np.sqrt(np.maximum(p1, 0)) * (1 - p2 / np.maximum(p1, 1e-12)) ** 2
        score[p1 <= 0] = -1
        order = np.argsort(-score)
        new = pool[order[:n_select]]
        ok = np.isfinite(pv[:, 0, 0])
        dirs[pool[ok]] = pv[ok, 0]
        changed = len(np.setdiff1d(new, sel))
        history.append({"iteration": it + 1, "changed": int(changed), "refitted": int(len(pool)),
                        "mean_score": round(float(score[order[:n_select]].mean()), 4)})
        log(f"  single-fibre selection, iteration {it + 1}: {changed} voxels changed ({len(pool)} re-fitted)")
        sel = new
        pool = pool[order[:keep]]
        if changed == 0:
            break
    return sel, dirs[sel], history


def estimate_responses(data: np.ndarray, bvals, bvecs, mask: np.ndarray, *, fa_threshold: float = 0.2,
                       sfwm_percent: float = 0.5, gm_percent: float = 2.0, csf_percent: float = 10.0,
                       lmax: int = 8, erode: int = 3, log=lambda m: None) -> ResponseEstimate:
    bvals = np.asarray(bvals, float)
    bvecs = np.asarray(bvecs, float)
    shell_b, sidx = shell_index(bvals)
    if shell_b[0] != 0:
        raise ValueError("response estimation needs b=0 volumes")
    if len(shell_b) < 2:
        raise ValueError("response estimation needs at least one diffusion-weighted shell")
    m = ndimage.binary_erosion(mask.astype(bool), iterations=erode) if erode else mask.astype(bool)
    y_all = data[m].astype(float)
    means = np.stack([y_all[:, sidx == s].mean(1) for s in range(len(shell_b))], 1)
    valid = np.all(means > 0, 1) & np.all(np.diff(means, axis=1) < 0, 1) & np.all(np.isfinite(y_all), 1)
    sdm = np.full(len(y_all), np.nan)
    sdm[valid] = np.log(means[valid, 0] / means[valid, -1])

    tens = fit_tensor(data, bvals, bvecs, m)
    fa = tens.fa[m]
    v1 = tens.v1[m]
    crude_wm = valid & (fa > fa_threshold)
    gm_csf = valid & ~crude_wm
    t_csf = otsu_threshold(sdm[gm_csf])
    wm_ref = crude_wm & (sdm < t_csf)
    gm_ref = gm_csf & (sdm < t_csf)
    csf_ref = gm_csf & (sdm >= t_csf)
    gi, ci = np.flatnonzero(gm_ref), np.flatnonzero(csf_ref)
    gi, ci = gi[_iqr_keep(sdm[gi])], ci[_iqr_keep(sdm[ci])]
    n_csf = max(10, int(round(len(ci) * csf_percent / 100)))
    csf_sel = ci[np.argsort(-sdm[ci])[:n_csf]]
    n_gm = max(10, int(round(len(gi) * gm_percent / 100)))
    gm_sel = gi[np.argsort(np.abs(sdm[gi] - np.median(sdm[gi])))[:n_gm]]
    wi = np.flatnonzero(wm_ref)
    n_wm = max(30, int(round(len(wi) * sfwm_percent / 100)))
    log(f"response voxels: refined WM {len(wi)}, GM {len(gi)}, CSF {len(ci)}; "
        f"selecting {n_wm} single-fibre WM, {n_gm} GM, {n_csf} CSF")
    sel, dirs, hist = tournier_single_fibre(y_all[wi], bvals, bvecs, v1[wi], fa[wi], n_wm, log=log)
    wm_sel = wi[sel]
    wm = wm_response_from_voxels(y_all[wm_sel], dirs, bvals, bvecs, lmax)
    gm = _iso_response(y_all[gm_sel], bvals)
    csf = _iso_response(y_all[csf_sel], bvals)

    labels = np.zeros(mask.shape, np.uint8)
    lab = np.zeros(len(y_all), np.uint8)
    lab[wm_sel], lab[gm_sel], lab[csf_sel] = 1, 2, 3
    labels[m] = lab
    report = {
        "method": "Dhollander-style unsupervised 3-tissue selection; Tournier 2013 single-fibre iteration",
        "shells": [round(float(b)) for b in shell_b],
        "sdm_csf_threshold": round(float(t_csf), 4),
        "refined_voxels": {"wm": int(len(wi)), "gm": int(len(gi)), "csf": int(len(ci))},
        "selected_voxels": {"wm": int(len(wm_sel)), "gm": int(len(gm_sel)), "csf": int(len(csf_sel))},
        "single_fibre_iterations": hist,
        "mean_fa_selected_wm": round(float(fa[wm_sel].mean()), 3),
        "mean_md_selected_mm2_s": {"wm": float(tens.md[m][wm_sel].mean()),
                                   "gm": float(tens.md[m][gm_sel].mean()),
                                   "csf": float(tens.md[m][csf_sel].mean())},
    }
    return ResponseEstimate(wm=wm, gm=gm, csf=csf, labels=labels, report=report)

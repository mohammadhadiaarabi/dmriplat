"""T1 processing for anatomically-constrained connectomes: registration, tissue segmentation,
5TT image, subject-specific parcellation, and T1 → diffusion alignment.

Methods, written from the papers:
* Bias field: N4 (Tustison et al. 2010; dmriplat.preproc.bias) inside the brain.
* Registration to an MNI T1 template (ICBM152 2009b nonlinear asymmetric, as distributed in
  DSI Studio's public atlas repository) with FastWarp: rigid, affine and SyN, template → subject;
  labels and priors are *pulled* onto the 1 mm T1 grid through the inverse mapping.
* Tissue segmentation: a three-class (CSF, GM, WM) Gaussian mixture on the bias-corrected
  intensities, with spatial priors from the template tissue map (CHA level-0 tissues, CC BY-SA
  4.0) — atlas-guided EM as in SPM's unified segmentation (Ashburner & Friston, NeuroImage
  2005) — and a Potts Markov random field solved by mean-field iterations, as in FSL FAST
  (Zhang et al., IEEE TMI 2001). Class posteriors serve as partial-volume estimates.
* 5TT image (MRtrix format: cortical GM, subcortical GM, WM, CSF, pathological): subcortical
  GM from the Melbourne subcortex atlas warped to the subject (MRtrix's 5ttgen uses FSL FIRST).
* Parcellation on the subject's own cortex: Schaefer labels pulled through the warp,
  restricted to the segmented cortical ribbon and propagated to fill it (nearest label within
  the ribbon) — the volumetric counterpart of projecting surface labels, as micapipe does
  with FreeSurfer surfaces; subcortical labels within subcortical GM; SUIT lobules within
  cerebellar grey matter.
* T1 → diffusion: rigid (6 dof) registration of the mean b0 to the T1 (correlation ratio),
  applied to image headers only, so the 5TT image and the parcellation keep 1 mm resolution
  in diffusion space (as MRtrix's ``mrtransform -linear`` without regridding).
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

TEMPLATE_FILES = {
    "human_T1w.nii.gz": "https://raw.githubusercontent.com/frankyeh/data-atlas/main/human/human_T1w.nii.gz",
    "human_tissue.nii.gz": "https://raw.githubusercontent.com/frankyeh/data-atlas/main/human/human_tissue.nii.gz",
}
# CHA level-0 codes in human_tissue.nii.gz (identified from T1 intensity and location)
WM_, CGM_, CBL_, DGM_, CSF_ = 1, 2, 3, 4, 5


def template_dir() -> Path:
    return Path(os.environ.get("DMRIPLAT_MODELS", Path.home() / ".dmriplat" / "models")) / "t1template"


def install_templates(directory=None, log=print) -> Path:
    d = Path(directory) if directory else template_dir()
    d.mkdir(parents=True, exist_ok=True)
    for f, url in TEMPLATE_FILES.items():
        if not (d / f).exists():
            log(f"downloading {f}")
            urllib.request.urlretrieve(url, d / f)
    (d / "NOTICE.txt").write_text(
        "human_T1w: ICBM152 2009b nonlinear asymmetric T1 (c) 1993-2004 Louis Collins, McConnell Brain Imaging "
        "Centre, MNI, McGill University; free use with this notice.\n"
        "human_tissue: Common Hierarchical Atlas level-0 tissues, CC BY-SA 4.0 (DSI Studio data-atlas, F.-C. Yeh).\n", encoding="utf-8")
    return d


def _downsample(img: np.ndarray, aff: np.ndarray, spacing: float, order: int = 1):
    zoom = np.abs(np.diag(aff)[:3]) / spacing
    out = ndimage.zoom(img, zoom, order=order)
    a = aff.copy()
    a[:3, :3] = aff[:3, :3] / zoom
    a[:3, 3] = aff[:3, 3] + aff[:3, :3] @ ((1 / zoom - 1) / 2)
    return out, a


def _pull(volume: np.ndarray, vol_affine: np.ndarray, warp, shape, affine, order: int = 0, chunk: int = 2_000_000,
          where: np.ndarray | None = None) -> np.ndarray:
    """Sample a template-space volume at each subject voxel through the inverse warp."""
    idx = np.argwhere(where) if where is not None else np.indices(shape).reshape(3, -1).T
    out = np.zeros(shape, np.float32 if order else volume.dtype)
    inv = np.linalg.inv(vol_affine)
    for s in range(0, len(idx), chunk):
        ii = idx[s:s + chunk]
        w = ii @ affine[:3, :3].T + affine[:3, 3]
        t = warp.inverse_points(w)
        v = t @ inv[:3, :3].T + inv[:3, 3]
        out[tuple(ii.T)] = ndimage.map_coordinates(volume, v.T, order=order, mode="constant", cval=0)
    return out


def _largest_component(m):
    lab, n = ndimage.label(m)
    if n == 0:
        return m
    return lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)


# ----------------------------------------------------------------------------- segmentation
def segment(t1: np.ndarray, brain: np.ndarray, priors: np.ndarray, beta: float = 0.6, iterations: int = 20,
            prior_weight: float = 0.8) -> tuple[np.ndarray, dict]:
    """3-class (CSF, GM, WM) atlas-guided EM + Potts MRF. priors (X,Y,Z,3). Returns posteriors."""
    m = brain.astype(bool)
    y = t1[m].astype(float)
    pri = priors[m] * prior_weight + (1 - prior_weight) / 3
    pri /= pri.sum(1, keepdims=True)
    post = pri.copy()
    mu = (post * y[:, None]).sum(0) / post.sum(0)
    var = (post * (y[:, None] - mu) ** 2).sum(0) / post.sum(0)
    full = np.zeros(t1.shape + (3,), np.float32)
    hist = []
    for it in range(iterations):
        lik = np.exp(-0.5 * (y[:, None] - mu) ** 2 / var) / np.sqrt(2 * np.pi * var)
        # Potts MRF (mean field): neighbours' current posteriors encourage the same class
        full[m] = post
        nb = np.stack([ndimage.uniform_filter(full[..., k], size=3) for k in range(3)], -1)[m] * 27 / 26 \
            - post / 26
        p = pri * lik * np.exp(beta * 6 * nb)
        post = p / np.maximum(p.sum(1, keepdims=True), 1e-300)
        mu_new = (post * y[:, None]).sum(0) / post.sum(0)
        var = np.maximum((post * (y[:, None] - mu_new) ** 2).sum(0) / post.sum(0), 1e-6 * y.var())
        shift = float(np.abs(mu_new - mu).max() / max(np.abs(mu).max(), 1e-9))
        mu = mu_new
        hist.append(round(shift, 6))
        if shift < 1e-4 and it > 4:
            break
    full[:] = 0
    full[m] = post
    return full, {"means": mu.round(3).tolist(), "sds": np.sqrt(var).round(3).tolist(), "iterations": len(hist)}


# ----------------------------------------------------------------------------- pipeline
@dataclass
class T1Result:
    five_tt: np.ndarray        # (X,Y,Z,5) cGM, sGM, WM, CSF, path — T1 grid
    labels: dict               # atlas name → int volume (T1 grid)
    nodes: dict                # atlas name → node list
    t1_affine: np.ndarray      # T1 voxel → T1 world
    t1_to_dwi: np.ndarray      # T1 world → DWI world (4×4)
    report: dict

    def affine_in_dwi(self) -> np.ndarray:
        return self.t1_to_dwi @ self.t1_affine


BRAIN_ML = (850.0, 1900.0)   # adult intracranial brain-mask volume (cerebrum, cerebellum, CSF)
GM_WM_RATIO = (0.8, 2.0)


def t1_plausibility(rep: dict) -> list:
    """Warnings when the template registration probably failed (e.g. a brain mask on the scalp)."""
    w = []
    v = rep.get("brain_mask_ml")
    if v is not None and not BRAIN_ML[0] <= v <= BRAIN_ML[1]:
        w.append(f"brain mask {v:.0f} ml is outside the adult range {BRAIN_ML[0]:.0f}–{BRAIN_ML[1]:.0f} ml: "
                 "the template registration has probably failed; check the T1 figure before using the connectome")
    vol = rep.get("volumes_ml", {})
    if vol.get("WM"):
        r = vol["GM"] / vol["WM"]
        if not GM_WM_RATIO[0] <= r <= GM_WM_RATIO[1]:
            w.append(f"grey/white matter volume ratio {r:.2f} is implausible (expected {GM_WM_RATIO[0]}–{GM_WM_RATIO[1]})")
    return w


def run_t1(t1_path, out_dir, *, dwi_ref=None, dwi_ref_affine=None, atlases=("schaefer-400-7",),
           subcortex="tian-s1", cerebellum="suit", template_directory=None, atlas_directory=None,
           cortex_source: str = "volume", freesurfer_dir=None, log=print) -> T1Result:
    """``cortex_source``: how Schaefer parcels are placed in the cortex. "volume" warps the MNI
    version (default); "surface" places them with the subject's cortical surfaces (FreeSurfer or
    FastSurfer folder in ``freesurfer_dir``, otherwise TopoFit on the T1; see surface_atlas.py);
    "auto" uses surfaces when available. Without usable surfaces the volume route is used and
    the report says so. "t1" keeps the MNI warp but corrects it with the subject's own
    anatomical regions (BrainChop on this T1; see t1_parcellation.guided): every atlas, cortex,
    subcortex and cerebellum (also "auto" without surfaces when BrainChop is installed). The
    atlas "dk-t1" is the subject's own 84-region Desikan-Killiany parcellation (BrainChop)."""
    from . import parcellation as parc
    from .autotrack import subject_to_template
    from .preproc.bias import correct, n4
    from .register import correlation_ratio, register
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    td = install_templates(template_directory, log=log)
    img = nib.load(str(t1_path))
    A = img.affine
    t1 = np.asarray(img.dataobj, np.float32)
    shape = t1.shape
    vs = np.sqrt((A[:3, :3] ** 2).sum(0))
    timg = nib.load(str(td / "human_T1w.nii.gz"))
    tis_img = nib.load(str(td / "human_tissue.nii.gz"))
    tis = np.asarray(tis_img.dataobj).astype(np.int16)
    rep = {}

    log("── T1: registration to the MNI template (pass 1, whole head, to find the brain)")
    tpl = np.asarray(timg.dataobj, np.float32)
    M = np.linalg.inv(tis_img.affine) @ timg.affine
    tpl_brain = ndimage.affine_transform((tis > 0).astype(np.uint8), M[:3, :3], M[:3, 3], output_shape=tpl.shape, order=0) > 0
    tpl_brain = ndimage.binary_fill_holes(ndimage.binary_closing(tpl_brain, iterations=4))
    warp, q1 = subject_to_template(t1, A, tpl, timg.affine, spacing=2.0, log=log, brain=tpl_brain)
    # brain mask: template tissue (any class) pulled to the T1, cleaned
    tis_lo, tis_aff = _downsample((tis > 0).astype(np.float32), tis_img.affine, 1.0)
    brain = _pull(tis_lo, tis_aff, warp, shape, A, order=1) > 0.5
    brain = ndimage.binary_fill_holes(_largest_component(brain))
    log("── T1: N4 bias correction")
    m4 = ndimage.binary_dilation(brain, iterations=2)
    res = n4(t1, m4, vs, spacing_mm=(100.0,), shrink=4, max_iter=300)
    t1c = correct(t1, res.field)
    log("── T1: registration to the MNI template (pass 2, bias-corrected, brain only)")
    m8 = np.ceil(8 / np.abs(np.diag(timg.affine)[:3])).astype(int)      # template cut to the brain + 8 mm: 40 % less memory
    sl = tuple(slice(max(0, s.start - m), s.stop + m) for s, m in zip(ndimage.find_objects(tpl_brain.astype(np.int8))[0], m8))
    cut = timg.affine.copy()
    cut[:3, 3] += cut[:3, :3] @ np.array([s.start for s in sl])
    warp, q2 = subject_to_template(t1c * brain, A, (tpl * tpl_brain)[sl], cut, spacing=1.0, log=log)
    rep["registration"] = {"pass1": q1, "pass2": q2}
    brain = ndimage.binary_fill_holes(_largest_component(_pull(tis_lo, tis_aff, warp, shape, A, order=1) > 0.5))

    log("── T1: tissue priors and segmentation")
    pri_t = {}
    for name, codes in (("csf", [CSF_]), ("cgm", [CGM_]), ("wm", [WM_]), ("dgm", [DGM_]), ("cbl", [CBL_])):
        oh = np.isin(tis, codes).astype(np.float32)
        lo, la = _downsample(ndimage.gaussian_filter(oh, 2.0), tis_img.affine, 1.0)  # σ 1 mm at 0.5 mm voxels
        pri_t[name] = _pull(lo, la, warp, shape, A, order=1, where=brain)
    p_csf = pri_t["csf"]
    p_gm = pri_t["cgm"] + pri_t["dgm"] + 0.6 * pri_t["cbl"]
    p_wm = pri_t["wm"] + 0.4 * pri_t["cbl"]
    pri = np.stack([p_csf, p_gm, p_wm], -1)
    pri /= np.maximum(pri.sum(-1, keepdims=True), 1e-6)
    post, seg_info = segment(t1c, brain, pri)
    rep["segmentation"] = seg_info
    vox_ml = float(np.prod(vs)) / 1000
    rep["volumes_ml"] = {k: round(float(post[..., i].sum() * vox_ml), 1) for i, k in enumerate(("CSF", "GM", "WM"))}
    rep["brain_mask_ml"] = round(float(brain.sum() * vox_ml), 1)
    rep["warnings"] = t1_plausibility(rep)
    for w in rep["warnings"]:
        log(f"[WARNING] {w}")

    log("── T1: parcellation on the subject's cortex")
    nodes, labels = {}, {}
    surf = None
    if cortex_source in ("surface", "auto") and any(a.startswith("schaefer") for a in atlases):
        from . import surface_atlas as sa
        try:
            surf = sa.get_surfaces(t1_path, out, freesurfer_dir, log=log)
            probe = sa.ribbon_mask(surf, shape, A)
            fit = float((probe & ndimage.binary_dilation(brain, iterations=2)).sum() / max(probe.sum(), 1))
            rep["surfaces"] = {"source": surf.source, "ribbon_inside_brain": round(fit, 3),
                               **{k: v for k, v in surf.info.items() if not k.startswith("_")}}
            if fit < 0.9:
                log(f"[WARNING] only {fit:.0%} of the surface ribbon lies in this T1's brain: the surfaces were made "
                    f"from another image or space; using the volume route")
                surf = None
        except Exception as exc:  # surfaces are optional
            log(f"[{'WARNING' if cortex_source == 'surface' else 'NOTE'}] no cortical surfaces ({exc}); "
                f"Schaefer parcels are placed by the MNI warp")
            surf = None
    sub_mask = None
    cbl_zone = pri_t["cbl"] > 0.3
    seg_bc = None
    from . import t1_parcellation as tp
    want_bc = tp.ATLAS in atlases or cortex_source == "t1" or (cortex_source == "auto" and surf is None
                                                               and tp.available())
    if want_bc:
        # the subject's own Desikan-Killiany parcellation (BrainChop MindSnap-104); its subcortical
        # structures then also define the 5TT's sub-cortical grey matter, and with cortex_source
        # "t1" it guides the placement of the template-space (functional) atlases
        try:
            seg_bc = tp.segment(t1_path, out / "T1w_brainchop_mindsnap.nii.gz", log=log)
            w_bc = tp.check(seg_bc, A)
            for w in w_bc:
                log(f"[WARNING] {w}")
            rep["brainchop"] = {"model": "mindsnap (MindSnap-104)", "warnings": w_bc}
            if not any("orientation" in w or "no brain" in w for w in w_bc):
                sub_mask = tp.subcortical_mask(seg_bc) & brain
                rep["subcortical_gm_source"] = "BrainChop"
            else:
                seg_bc = None
        except Exception as exc:
            if tp.ATLAS in atlases or cortex_source == "t1":
                raise RuntimeError(f"the subject's own T1 parcellation needs BrainChop: {exc}") from exc
            log(f"  [NOTE] BrainChop not used ({exc})")
            seg_bc = None
    rep["alignment_check"] = alignment_check(warp, q2, seg_bc, A, td, log=log)
    if rep["alignment_check"].get("warning"):
        rep["warnings"].append(rep["alignment_check"]["warning"])
        log(f"[WARNING] {rep['alignment_check']['warning']}")
    for a in atlases:
        if a == tp.ATLAS:
            if seg_bc is None:
                raise RuntimeError(f"{tp.ATLAS}: BrainChop's segmentation failed its checks (see the warnings)")
            final = tp.dk_labels(seg_bc)
            final[~ndimage.binary_dilation(brain, iterations=2)] = 0
            labels[a], nodes[a] = final, tp.nodes()
            present = np.unique(final[final > 0])
            rep.setdefault("parcellation", {})[a] = {"nodes": len(nodes[a]), "present": int(len(present)),
                                                     "source": "BrainChop MindSnap-104 on this T1"}
            rep.setdefault("cortex_source", {})[a] = {"route": "subject T1 (BrainChop)"}
            continue
        At = parc.combined_atlas(a, subcortex, cerebellum, atlas_directory)
        if At.dropped:
            log(f"  {a}: left out {len(At.dropped)} region(s) under 0.1 ml (too small for tractography): "
                + ", ".join(f"{x['name']} ({x['ml']} ml)" for x in At.dropped))
        lab = _pull(At.labels.astype(np.int32), At.affine, warp, shape, A, order=0,
                    where=ndimage.binary_dilation(brain, iterations=2)).astype(np.int32)
        struct = np.array(["bg"] + [nd["structure"] for nd in At.nodes])
        s_of = struct[lab]
        gm = post[..., 1]
        # subcortical nodes: inside the warped structures, not CSF
        sub = (s_of == "subcortex") & (post[..., 0] < 0.5)
        # cortical ribbon of the cerebrum: GM-dominant voxels outside subcortex and cerebellum
        ribbon = (gm > post[..., 2]) & (gm > post[..., 0]) & brain & ~sub & ~cbl_zone
        if surf is not None and a.startswith("schaefer"):
            from . import surface_atlas as sa
            svol, srep = sa.cortex_volume(surf, a, At.nodes, shape, A, log=log)
            cort_lab = np.where(~sub & ~cbl_zone, svol, 0)
            ribbon = cort_lab > 0
            rep.setdefault("cortex_source", {})[a] = {"route": "surface", "source": surf.source, **srep}
        else:
            cort_lab = np.where((s_of == "cortex") & ribbon, lab, 0)
            # propagate labels to unlabelled ribbon voxels (nearest labelled ribbon voxel, ≤ 6 mm)
            d, ind = ndimage.distance_transform_edt(cort_lab == 0, sampling=vs, return_indices=True)
            fill = ribbon & (cort_lab == 0) & (d <= 6.0)
            cort_lab[fill] = cort_lab[tuple(ind[:, fill])]
            rep.setdefault("cortex_source", {})[a] = {"route": "volume"}
        cbl = (s_of == "cerebellum") & (gm > 0.4)
        final = np.zeros(shape, np.int32)
        final[cort_lab > 0] = cort_lab[cort_lab > 0]
        final[sub] = lab[sub]
        final[cbl] = lab[cbl]
        if seg_bc is not None and cortex_source in ("t1", "auto") and rep["cortex_source"][a]["route"] == "volume":
            final = _anatomy_guided(a, At, lab, s_of, seg_bc, td, vs, rep, log)
        labels[a], nodes[a] = final, At.nodes
        if sub_mask is None:
            sub_mask = sub
        present = np.unique(final[final > 0])
        rep.setdefault("parcellation", {})[a] = {"nodes": len(At.nodes), "present": int(len(present)),
                                                 "dropped_small_regions": At.dropped,
                                                 "ribbon_voxels_labelled": round(float((cort_lab > 0)[ribbon].mean()), 4)}

    # 5TT: cGM, sGM, WM, CSF, pathological
    five = np.zeros(shape + (5,), np.float32)
    s = sub_mask
    five[..., 0] = np.where(s, 0, post[..., 1])
    five[..., 1] = np.where(s, post[..., 1] + post[..., 2], 0)
    five[..., 2] = np.where(s, 0, post[..., 2])
    five[..., 3] = post[..., 0]
    five[~brain] = 0

    T_t1_dwi = np.eye(4)
    if dwi_ref is not None:
        log("── T1: rigid registration of the diffusion reference to the T1")
        from . import greedy_backend as gb
        from .register import nmi, resample
        # Several candidates, kept by how well the diffusion reference matches the T1 inside the
        # brain (NMI): Greedy alone landed 4–12 mm off on ds001226 CON01 depending on its start
        # (NMI 1.009, 36 Schaefer nodes then fell outside the diffusion mask), dmriplat's own
        # registration fitted better (1.021).
        def fit_nmi(M):
            r = resample(dwi_ref, dwi_ref_affine, t1c.shape, A, M, order=1)
            return float(nmi(t1c[brain], r[brain]))
        cands = []
        if gb.available():
            try:
                M = gb.linear(t1c * brain, A, dwi_ref, dwi_ref_affine, dof=6, fixed_mask=brain, metric="NMI")
                if gb.plausible(M, 1.05):
                    cands.append(("greedy", M, {}))
            except Exception as exc:
                log(f"  Greedy unavailable ({exc}); using dmriplat's own registration")
        reg = register(t1c * brain, A, dwi_ref, dwi_ref_affine, dof=6, fixed_mask=brain, metric=correlation_ratio)
        cands.append(("native", reg.matrix, {"rotation_deg": np.round(reg.rotation_deg, 2).tolist()}))
        scored = [(fit_nmi(M), name, M, extra) for name, M, extra in cands]
        best = max(scored, key=lambda x: x[0])
        T_t1_dwi = best[2]  # T1 world → DWI world
        rep["t1_to_dwi"] = {"backend": best[1], "translation_mm": np.round(T_t1_dwi[:3, 3], 2).tolist(), **best[3],
                            "nmi": round(best[0], 4),
                            "candidates": {n: {"nmi": round(s, 4), "translation_mm": np.round(M[:3, 3], 2).tolist()}
                                           for s, n, M, _ in scored}}
        log("  T1 → DWI: " + ", ".join(f"{n} NMI {s:.4f}" for s, n, _, _ in scored) + f" → {best[1]}")
    A_dwi = T_t1_dwi @ A
    # outputs
    sv = lambda arr, name, aff=A: nib.save(nib.Nifti1Image(arr, aff), str(out / name))  # noqa: E731
    sv(t1c.astype(np.float32), "T1w_n4.nii.gz")
    sv(brain.astype(np.uint8), "T1w_brainmask.nii.gz")
    sv(post, "T1w_pve_csf-gm-wm.nii.gz")
    sv(five, "T1w_5tt.nii.gz")
    sv(five, "T1w_5tt_space-dwi.nii.gz", A_dwi)
    for a in atlases:
        sv(labels[a], f"T1w_atlas-{a}.nii.gz")
        sv(labels[a], f"T1w_atlas-{a}_space-dwi.nii.gz", A_dwi)
    np.savetxt(out / "T1w_to_dwi_world.txt", T_t1_dwi, fmt="%.8f", header="4x4: T1 world (RAS mm) -> DWI world")
    save_warp(warp, out / "T1w_template_warp.npz")
    rep["seconds"] = round(time.time() - t0, 1)
    (out / "t1.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    return T1Result(five, labels, nodes, A, T_t1_dwi, rep)


def _anatomy_guided(name, At, lab, s_of, seg, template_dir, vs, rep, log) -> np.ndarray:
    """Template-space atlas ``At`` (warped to the subject as ``lab``) placed on the subject's own
    anatomical regions (BrainChop): see t1_parcellation.guided."""
    from . import t1_parcellation as tp
    seg_mni, aff_mni = tp.template_segmentation(template_dir, log=log)
    N = tp.compatibility(At.labels, At.affine, seg_mni, aff_mni, len(At.nodes))
    struct = np.array(["bg"] + [nd["structure"] for nd in At.nodes])
    final = np.zeros(lab.shape, np.int32)
    tot = {"kept": 0, "reassigned": 0, "filled": 0}
    for st in ("cortex", "subcortex", "cerebellum"):
        if not (struct == st).any():
            continue
        g, s = tp.guided(np.where(s_of == st, lab, 0), seg, N, vs, tp.node_classes_for(st), node_ok=struct == st)
        final[g > 0] = g[g > 0]
        for k in tot:
            tot[k] += s[k]
    n = max(sum(tot.values()), 1)
    present = len(np.unique(final[final > 0]))
    rep["cortex_source"][name] = {"route": "anatomy-guided (subject T1 regions, BrainChop)",
                                  "voxels_kept": round(tot["kept"] / n, 4),
                                  "voxels_moved_to_compatible_parcel": round(tot["reassigned"] / n, 4),
                                  "voxels_filled": round(tot["filled"] / n, 4)}
    log(f"  {name}: placed on the subject's own anatomical regions: {100 * tot['kept'] / n:.1f}% of voxels kept the "
        f"warped parcel, {100 * tot['reassigned'] / n:.1f}% moved to an anatomically compatible one, "
        f"{100 * tot['filled'] / n:.1f}% filled; {present} of {len(At.nodes)} parcels present")
    return final


def alignment_check(warp, quality: dict, seg_bc, affine, template_directory=None, log=lambda m: None) -> dict:
    """Is the subject really better aligned with the template after SyN than after the linear step?

    With BrainChop's segmentation of this T1: mean overlap (Dice) of brain structures with the
    template's own segmentation, which the registration never saw. Without it: the correlation
    of the two images. ``warning`` is set when the nonlinear step did not help, when it folded,
    or when the match is poor."""
    r = {"folded_share": quality.get("folded_share")}
    msg = None
    if seg_bc is not None:
        from . import t1_parcellation as tp
        st, sa = tp.template_segmentation(template_directory, log=log)
        st, a2 = np.asarray(st)[::2, ::2, ::2], sa @ np.diag([2.0, 2.0, 2.0, 1.0])
        groups = [[c] for c in tp.SUBCORTICAL + tp.CEREBELLAR] + [
            [tp.IDX[f"{s}-{n}"]] for n in ("Cerebral-White-Matter", "Lateral-Ventricle") for s in ("Left", "Right")] \
            + [list(range(1, 35)), list(range(35, 69)), [tp.IDX["Brain-Stem"]]]
        for key, lin in (("dice_linear", True), ("dice_nonlinear", False)):
            m = warp.sample(seg_bc, affine, st.shape, a2, order=0, linear_only=lin)
            d = []
            for g in groups:
                x, y = np.isin(m, g), np.isin(st, g)
                if y.any():
                    d.append(2 * (x & y).sum() / (x.sum() + y.sum()))
            r[key] = round(float(np.mean(d)), 3)
        r["measure"] = "overlap (Dice) of BrainChop structures with the template"
        a, b, low = r["dice_linear"], r["dice_nonlinear"], 0.6
        log(f"  alignment check: structures overlap {a:.2f} after the linear step, {b:.2f} after SyN")
    else:
        r["measure"] = "correlation with the template"
        a, b, low = quality["affine_correlation"], quality["nonlinear_correlation"], 0.5
    if b <= a:
        msg = (f"the alignment to MNI is not better than a simple linear one ({r['measure']}: {a:.2f} linear, {b:.2f} "
               "nonlinear): check the T1 figure before using atlas regions or MNI maps")
    elif b < low:
        msg = (f"the alignment to MNI is poor ({r['measure']}: {b:.2f}): check the T1 figure before using atlas "
               "regions or MNI maps")
    elif (r["folded_share"] or 0) > 0.01:
        msg = f"the alignment to MNI folds in {100 * r['folded_share']:.1f}% of the space: check the T1 figure"
    if msg:
        r["warning"] = msg
    return r


def save_warp(warp, path) -> None:
    """The template → T1 mapping (for later steps that place other template-space data, e.g.
    the cerebellar tract atlas)."""
    A, u, v = warp.grid_affine, warp.disp, warp.inv_disp
    # a 1 mm field is stored at 2 mm (SyN's fields are smooth: mean change 0.03 mm, at most 0.3 mm
    # on ds001226 CON01), in half precision: 7 MB instead of 110 MB per scan
    if v is not None and np.sqrt((A[:3, :3] ** 2).sum(0)).max() < 1.25:
        A, u, v = A @ np.diag([2.0, 2.0, 2.0, 1.0]), u[:, ::2, ::2, ::2], v[:, ::2, ::2, ::2]
    extra = {} if v is None else {"inv_disp": np.asarray(v, np.float16)}
    np.savez_compressed(str(path), affine_T=warp.affine_T, grid_affine=A,
                        disp=np.asarray(u, np.float32 if v is None else np.float16), **extra)


def aligned_with_old_method(t1_dir) -> bool:
    """True for a T1 folder made before 0.35.0 (demons instead of FastWarp)."""
    try:
        reg = json.loads((Path(t1_dir) / "t1.json").read_text(encoding="utf-8")).get("registration") or {}
    except (OSError, ValueError):
        return False
    q = reg.get("pass2") or reg.get("pass1") or {}
    return bool(q) and not q.get("method")


def atlases_in(t1_dir) -> tuple:
    """The parcellations a T1 folder holds (dk-t1 when there is none)."""
    n = len("T1w_atlas-")
    return tuple(f.name[n:-len(".nii.gz")] for f in sorted(Path(t1_dir).glob("T1w_atlas-*.nii.gz"))
                 if not f.name.endswith("_space-dwi.nii.gz")) or ("dk-t1",)


def load_warp(path):
    from .nonlinear import Warp
    z = np.load(str(path))
    return Warp(z["affine_T"], z["disp"].astype(np.float32), z["grid_affine"], [],
                z["inv_disp"].astype(np.float32) if "inv_disp" in z.files else None)


def load_t1_result(out_dir, atlases, subcortex="tian-s1", cerebellum="suit", atlas_directory=None) -> T1Result:
    """Reload a finished run_t1 output folder (for resuming a connectome run)."""
    from . import parcellation as parc
    out = Path(out_dir)
    five_img = nib.load(str(out / "T1w_5tt.nii.gz"))
    labels, nodes = {}, {}
    for a in atlases:
        labels[a] = np.asarray(nib.load(str(out / f"T1w_atlas-{a}.nii.gz")).dataobj).astype(np.int32)
        if a == "dk-t1":
            from . import t1_parcellation as tp
            nodes[a] = tp.nodes()
        else:
            nodes[a] = parc.combined_atlas(a, subcortex, cerebellum, atlas_directory).nodes
    T = np.loadtxt(out / "T1w_to_dwi_world.txt")
    rep = json.loads((out / "t1.json").read_text(encoding="utf-8"))
    return T1Result(np.asarray(five_img.dataobj, np.float32), labels, nodes, five_img.affine, T, rep)

"""dmri-connectome: micapipe-style structural connectomes from dmriplat outputs.

    FOD normalisation → registration to the QA template → parcellations in subject space →
    tissue map + GM–WM interface seeds → probabilistic ACT tracking → SIFT2-style weights →
    matrices (weighted, count, edge length, FA/MD) per parcellation → graph measures, figures.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np

from . import parcellation as parc
from .act import ProbParams, gmwmi_mask, mtnormalise, tissue_map, track_probabilistic
from .connectome import build, graph_measures
from .sift2 import sift2
from .tracking import save_streamlines

TEMPLATE_URL = "https://raw.githubusercontent.com/frankyeh/data-atlas/main/human/human_QA.nii.gz"


def _template(directory) -> Path:
    import urllib.request
    d = Path(directory) if directory else parc.atlas_dir()
    d.mkdir(parents=True, exist_ok=True)
    t = d / "human_QA.nii.gz"
    if not t.exists():
        urllib.request.urlretrieve(TEMPLATE_URL, t)
    return t


def _stem(p: Path) -> str:
    return p.name.replace(".nii.gz", "").replace(".nii", "")


def node_coverage(labels: np.ndarray, label_affine: np.ndarray, mask: np.ndarray, mask_affine: np.ndarray,
                  n_nodes: int) -> np.ndarray:
    """Fraction of each node's voxels that fall inside the diffusion brain mask (and so inside the
    diffusion field of view): nodes cut off by a short slab cannot have connections."""
    idx = np.argwhere(labels > 0)
    lab = labels[tuple(idx.T)]
    vox = np.rint((np.linalg.inv(mask_affine) @ label_affine @ np.c_[idx, np.ones(len(idx))].T)[:3].T).astype(int)
    inside = np.all((vox >= 0) & (vox < np.array(mask.shape[:3])), axis=1)
    ok = np.zeros(len(idx), bool)
    ok[inside] = mask[tuple(vox[inside].T)]
    tot = np.bincount(lab, minlength=n_nodes + 1)[1:]
    cov = np.bincount(lab[ok], minlength=n_nodes + 1)[1:]
    return np.where(tot > 0, cov / np.maximum(tot, 1), 0.0)


def run_connectome(fod_path, gm_path, csf_path, peaks_path, mask_path, reg_image, out_dir, *,
                   atlases=("schaefer-100-7", "schaefer-400-7"), subcortex="tian-s1", cerebellum="suit",
                   n_tracts: int = 100000, maps: dict | None = None, atlas_directory=None, seed: int = 0,
                   t1_result=None, resume: bool = False, prob: dict | None = None, log=print) -> dict:
    """``prob``: probabilistic tracking settings (``act.ProbParams`` fields: angle_deg, step_mm,
    cutoff, min_length_mm, max_length_mm)."""
    from .autotrack import subject_to_template
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    timings = {}
    fimg = nib.load(str(fod_path))
    aff = fimg.affine
    fod = np.asarray(fimg.dataobj, np.float32)
    csf = np.asarray(nib.load(str(csf_path)).dataobj, np.float32)
    csf = csf[..., 0] if csf.ndim == 4 else csf
    if gm_path is not None and Path(gm_path).exists():
        gm = np.asarray(nib.load(str(gm_path)).dataobj, np.float32)
        gm = gm[..., 0] if gm.ndim == 4 else gm
    elif t1_result is not None:
        # two-tissue CSD (single-shell data): no GM compartment; the T1 supplies the tissue map,
        # and the intensity normalisation uses WM + CSF only (as mtnormalise allows)
        gm = np.zeros_like(csf)
        log("[INFO] no GM compartment in the FODs (single-shell data): tissues from the T1")
    else:
        raise ValueError("the FODs have no GM compartment (two-tissue CSD from single-shell data) and no T1 "
                         "was given: anatomically-constrained tracking needs grey matter — add the T1 (--t1)")
    mask = np.asarray(nib.load(str(mask_path)).dataobj) > 0
    peaks = np.asarray(nib.load(str(peaks_path)).dataobj, np.float32)
    peaks = peaks.reshape(peaks.shape[:3] + (-1, 3))
    nrm = np.linalg.norm(np.nan_to_num(peaks), axis=-1, keepdims=True)
    pdir = np.where(nrm > 0, np.nan_to_num(peaks) / np.maximum(nrm, 1e-12), np.nan)

    log("── connectome: FOD normalisation")
    fodn, gmn, csfn, field = mtnormalise(fod, gm, csf, mask)
    t = time.time()
    if t1_result is None:
        log("── connectome: registration to the QA template (no T1: diffusion-based tissues and parcels)")
        rimg = nib.load(str(reg_image))
        rdat = np.asarray(rimg.dataobj, np.float32)
        rdat = rdat[..., 0] if rdat.ndim == 4 else rdat
        timg = nib.load(str(_template(atlas_directory)))
        warp, reg_q = subject_to_template(rdat, rimg.affine, np.asarray(timg.dataobj, np.float32), timg.affine,
                                          log=log)
    else:
        reg_q = {"route": "T1", **t1_result.report.get("registration", {}),
                 "alignment_check": t1_result.report.get("alignment_check"),
                 "t1_to_dwi": t1_result.report.get("t1_to_dwi"),
                 "brain_mask_ml": t1_result.report.get("brain_mask_ml"),
                 "warnings": t1_result.report.get("warnings", [])}
    timings["registration_s"] = round(time.time() - t, 1)

    labels, atl, label_aff = {}, {}, aff
    if t1_result is not None:
        # T1 route: 1 mm tissue map and parcellation, placed in diffusion world space
        label_aff = t1_result.affine_in_dwi()
        for a in atlases:
            labels[a] = t1_result.labels[a]
            atl[a] = parc.Atlas(t1_result.labels[a], label_aff, t1_result.nodes[a])
        tissues = t1_result.five_tt[..., :4]
        seeds = gmwmi_mask(tissues, t1_result.five_tt.sum(-1) > 0.5)
        # WM fraction on the FOD grid (SIFT2 processing mask): T1 WM sampled at FOD voxel centres
        from scipy import ndimage as _nd
        to_t1 = np.linalg.inv(label_aff) @ aff
        ijk = np.indices(mask.shape).reshape(3, -1).T
        q = ijk @ to_t1[:3, :3].T + to_t1[:3, 3]
        wm_dwi = _nd.map_coordinates(tissues[..., 2], q.T, order=1).reshape(mask.shape)
        tissue_aff = label_aff
    else:
        tissue_aff = None
    if t1_result is None and "dk-t1" in atlases:
        raise ValueError("the dk-t1 parcellation is made from the subject's T1: add --t1 (T1 route)")
    for a in (atlases if t1_result is None else ()):
        A = parc.combined_atlas(a, subcortex, cerebellum, atlas_directory)
        if A.dropped:
            log(f"  {a}: left out {len(A.dropped)} region(s) under 0.1 ml: " + ", ".join(x["name"] for x in A.dropped))
        lab = parc.to_subject(A, warp, mask.shape, aff, mask)
        labels[a], atl[a] = lab, A
        nib.save(nib.Nifti1Image(lab.astype(np.int32), aff), str(out / f"atlas-{a}_dseg.nii.gz"))
    if t1_result is None:
        sub_mask = np.zeros(mask.shape, bool)
        first = atl[atlases[0]]
        for nd in first.nodes:
            if nd["structure"] == "subcortex":
                sub_mask |= labels[atlases[0]] == nd["index"]
        tissues = tissue_map(fodn, gmn, csfn, mask, sub_mask)
        seeds = gmwmi_mask(tissues, mask)
        wm_dwi = tissues[..., 2]
        nib.save(nib.Nifti1Image(tissues.astype(np.float32), aff), str(out / "tissues_cGM-sGM-WM-CSF.nii.gz"))

    log(f"── connectome: probabilistic ACT tracking ({n_tracts} streamlines)")
    t = time.time()
    tck = out / f"tractogram_iFOD1-ACT_{n_tracts}.tck"
    if resume and tck.exists() and (out / "tracking.json").exists():
        from .tracking import load_streamlines
        log(f"  resuming: reusing {tck.name}")
        sl = [np.asarray(x, np.float32) for x in load_streamlines(tck)]
        tinfo = json.loads((out / "tracking.json").read_text(encoding="utf-8"))
    else:
        sl, tinfo = track_probabilistic(fodn, tissues, mask, aff, seeds, ProbParams(n_tracts=n_tracts, seed=seed, **(prob or {})),
                                        log=log, tissue_affine=tissue_aff)
        save_streamlines(sl, tck)
        (out / "tracking.json").write_text(json.dumps(tinfo) + "\n", encoding="utf-8")
    timings["tracking_s"] = round(time.time() - t, 1)
    log("── connectome: SIFT2-style weights")
    t = time.time()
    s2 = sift2(sl, fodn, pdir, wm_dwi, mask, aff, log=log)
    timings["sift2_s"] = round(time.time() - t, 1)
    np.savetxt(out / "sift2_weights.txt", s2.weights, fmt="%.6g")
    tdi = np.zeros(mask.shape, np.float32)
    inv = np.linalg.inv(aff)
    for s, w in zip(sl, s2.weights):
        v = np.unique(np.clip(np.rint(s @ inv[:3, :3].T + inv[:3, 3]).astype(int), 0, np.array(mask.shape) - 1), axis=0)
        tdi[tuple(v.T)] += w
    nib.save(nib.Nifti1Image(tdi, aff), str(out / "tdi_sift2.nii.gz"))

    loaded_maps = {k: (np.asarray(nib.load(str(v)).dataobj, np.float32), nib.load(str(v)).affine)
                   for k, v in (maps or {}).items()}
    loaded_maps = {k: ((im[..., 0] if im.ndim == 4 else im), a_) for k, (im, a_) in loaded_maps.items()}
    summary = {"route": "T1 (5TT + cortical-ribbon parcellation)" if t1_result is not None else "diffusion only",
               "registration": reg_q, "tracking": tinfo, "sift2": s2.report, "atlases": {},
               "parameters": {"step_mm": 0.5, "angle_deg": 22.5, "cutoff": 0.06, "length_mm": [10, 400],
                              "seeding": "GM-WM interface", "assignment_radius_mm": 4.0}}
    for a in atlases:
        d = out / a
        d.mkdir(exist_ok=True)
        C = build(sl, labels[a], label_aff, atl[a].nodes, s2.weights, loaded_maps)
        np.savetxt(d / "connectome_sift2.txt", C.weighted, fmt="%.6g")
        np.savetxt(d / "connectome_count.txt", C.count, fmt="%d")
        np.savetxt(d / "edge_lengths.txt", C.length, fmt="%.4g")
        for k, m in C.maps.items():
            np.savetxt(d / f"connectome_mean{k}.txt", m, fmt="%.6g")
        cov = node_coverage(labels[a], label_aff, mask, aff, len(C.nodes))
        cols = ["index", "name", "structure", "hemisphere", "network"]
        (d / "nodes.tsv").write_text("\t".join(cols + ["dwi_coverage"]) + "\n" + "\n".join(
            "\t".join([str(nd[c]) for c in cols] + [f"{cv:.3f}"]) for nd, cv in zip(C.nodes, cov)) + "\n", encoding="utf-8")
        # split-half reliability: two random halves of the tractogram → two connectomes
        hrng = np.random.default_rng(seed + 1)
        perm = hrng.permutation(len(sl))
        h1, h2 = perm[: len(sl) // 2], perm[len(sl) // 2:]
        C1 = build([sl[i] for i in h1], labels[a], label_aff, atl[a].nodes, s2.weights[h1]).weighted
        C2 = build([sl[i] for i in h2], labels[a], label_aff, atl[a].nodes, s2.weights[h2]).weighted
        both = np.triu((C1 > 0) | (C2 > 0), 1)
        r_edge = float(np.corrcoef(np.log1p(C1[both]), np.log1p(C2[both]))[0, 1]) if both.sum() > 2 else float("nan")
        r_str = float(np.corrcoef(C1.sum(1), C2.sum(1))[0, 1])
        g = graph_measures(C.weighted)
        nodal = g.pop("nodal")
        (d / "nodal_measures.tsv").write_text("name\t" + "\t".join(nodal) + "\n" + "\n".join(
            C.nodes[i]["name"] + "\t" + "\t".join(f"{nodal[k][i]:.6g}" for k in nodal) for i in range(len(C.nodes))) + "\n", encoding="utf-8")
        g["assigned_streamline_fraction"] = round(C.assigned_fraction, 4)
        unconnected = C.weighted.sum(1) == 0
        g["nodes_without_connections"] = int(unconnected.sum())
        outside = cov < 0.5
        g["nodes_outside_dwi_coverage"] = [C.nodes[i]["name"] for i in np.flatnonzero(outside)]
        g["unconnected_nodes_within_coverage"] = int((unconnected & ~outside).sum())
        if outside.any():
            log(f"[WARNING] {a}: {int(outside.sum())} nodes are < 50 % inside the diffusion brain mask / field of "
                f"view (e.g. {', '.join(g['nodes_outside_dwi_coverage'][:4])}); their connections are missing or "
                "underestimated — exclude them from group analyses")
        g["split_half_reliability"] = {
            "edge_log_weight_r": round(r_edge, 3), "edge_r_full_tractogram_estimate": round(2 * r_edge / (1 + r_edge), 3),
            "node_strength_r": round(r_str, 3),
            "note": "two random halves of the tractogram; full-size estimate by Spearman-Brown"}
        summary["atlases"][a] = g
        (d / "graph_measures.json").write_text(json.dumps(g, indent=2) + "\n", encoding="utf-8")
        try:
            figures(C, labels[a], label_aff, nodal, d, a)
        except Exception as exc:  # figures are optional
            log(f"  (figures skipped: {exc})")
    timings["total_min"] = round((time.time() - t0) / 60, 1)
    summary["timings"] = timings
    (out / "connectome.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def figures(C, labels, affine, nodal, out_dir, name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    struct = [nd["structure"] for nd in C.nodes]
    net = [nd["network"] for nd in C.nodes]
    bounds = [i for i in range(1, len(C.nodes)) if (struct[i], net[i]) != (struct[i - 1], net[i - 1])]
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.6))
    for k, (M, title, cm) in enumerate(((np.log10(1 + C.weighted), "log10(1 + SIFT2-weighted)", "magma"),
                                        (np.where(C.weighted > 0, C.length, np.nan), "mean edge length (mm)", "viridis"),
                                        (np.log10(1 + C.count), "log10(1 + streamline count)", "magma"))):
        cmap = plt.get_cmap(cm).copy()
        cmap.set_bad("white")
        im = ax[k].imshow(M, cmap=cmap, interpolation="nearest")
        for bnd in bounds:
            ax[k].axhline(bnd - 0.5, color="w", lw=0.3)
            ax[k].axvline(bnd - 0.5, color="w", lw=0.3)
        ax[k].set_title(title, fontsize=9)
        plt.colorbar(im, ax=ax[k], fraction=0.046)
    fig.suptitle(f"{name}: subcortex · cortex (Schaefer networks) · cerebellum", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_dir / "matrices.png", dpi=110)
    plt.close(fig)
    # glass-brain connectogram: node centroids, strongest 1.5 % of edges
    cent = np.array([(np.argwhere(labels == nd["index"]).mean(0) if (labels == nd["index"]).any() else [np.nan] * 3)
                     for nd in C.nodes])
    cw = cent @ affine[:3, :3].T + affine[:3, 3]
    W = np.triu(C.weighted, 1)
    cereb = np.array([s_ == "cerebellum" for s_ in struct])
    W[cereb[:, None] | cereb[None, :]] = 0  # cerebellar lobules (large parcels) would dominate the display
    thr = np.percentile(W[W > 0], 98.5) if (W > 0).any() else np.inf
    ii, jj = np.nonzero(W >= thr)
    colours = {"subcortex": "tab:orange", "cortex": "tab:blue", "cerebellum": "tab:green"}
    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    st = nodal["strength"]
    for k, (x, y, t) in enumerate(((0, 1, "axial (top)"), (1, 2, "sagittal (right)"), (0, 2, "coronal (from behind)"))):
        for i, j in zip(ii, jj):
            ax[k].plot(cw[[i, j], x], cw[[i, j], y], color="0.3", lw=0.3 + 2 * W[i, j] / W.max(), alpha=0.5,
                       rasterized=True)
        ax[k].scatter(cw[:, x], cw[:, y], s=4 + 60 * st / st.max(), c=[colours[s] for s in struct], alpha=0.8, lw=0)
        ax[k].set_aspect("equal")
        ax[k].set_title(t, fontsize=9)
        ax[k].axis("off")
    fig.suptitle(f"{name}: strongest 1.5 % of cerebral connections; node size = strength "
                 "(orange subcortex, blue cortex, green cerebellum)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "connectogram.png", dpi=110)
    plt.close(fig)


def main(argv=None) -> int:
    from .logutil import stamped
    p = argparse.ArgumentParser(
        prog="dmri-connectome",
        description="micapipe-style structural connectomes: probabilistic ACT tracking, SIFT2-style weights, "
                    "Schaefer/Tian/SUIT parcellations, weighted/edge-length/FA matrices and graph measures. "
                    "Takes a dmri-preproc output folder run with --recon csd (and ideally gqi).")
    p.add_argument("preproc_dir", help="dmri-preproc output folder (needs FOD/ and TENSOR/)")
    p.add_argument("-o", "--out", help="output folder (default <preproc_dir>/CONNECTOME)")
    p.add_argument("--atlases", default="schaefer-100-7,schaefer-400-7",
                   help="cortical parcellations, e.g. schaefer-200-17 (100–1000 parcels, 7 or 17 networks)")
    p.add_argument("--subcortex", default="tian-s1")
    p.add_argument("--cerebellum", default="suit")
    p.add_argument("--streamlines", type=int, default=100000)
    p.add_argument("--atlas-dir")
    p.add_argument("--cortex-source", choices=("volume", "t1", "surface", "auto"), default="volume",
                   help="Schaefer parcels: MNI warp (volume) or the subject's cortical surfaces (surface/auto)")
    p.add_argument("--freesurfer-dir", help="FreeSurfer/FastSurfer subject folder; otherwise TopoFit is used")
    p.add_argument("--t1", help="T1-weighted image (recommended): 5TT and parcellation from the T1, as micapipe")
    p.add_argument("--resume", action="store_true", help="reuse finished T1 results and tractogram in the output folder")
    p.add_argument("--threads", type=int, default=None,
                   help="CPU cores to use (default: all; or set DMRIPLAT_THREADS)")
    p.add_argument("--device", choices=["auto", "cpu", "mps", "cuda", "torch-cpu"], default=None,
                   help="compute device: auto (default: Apple GPU or NVIDIA GPU if present, else CPU), "
                        "cpu, mps (Apple GPU), cuda (NVIDIA), torch-cpu; or set DMRIPLAT_DEVICE")
    a = p.parse_args(argv)
    from . import accel
    accel.set_device(a.device)
    accel.set_threads(a.threads)
    d = Path(a.preproc_dir)
    fod = sorted((d / "FOD").glob("*_wmfod.nii.gz"))
    if not fod:
        print("error: no FOD/*_wmfod.nii.gz — run dmri-preproc with --recon csd", file=sys.stderr)
        return 2
    st = fod[0].name.replace("_wmfod.nii.gz", "")
    tens = d / "TENSOR"
    gqi = sorted((d / "GQI").glob("*_gqi_qa.nii.gz"))
    reg = gqi[0] if gqi else tens / f"{st}_FA.nii.gz"
    names = a.atlases.split(",")
    parc.install(tuple(names) + tuple(x for x in (a.subcortex, a.cerebellum) if x), a.atlas_dir)
    maps = {"FA": tens / f"{st}_FA.nii.gz", "MD": tens / f"{st}_MD.nii.gz"}
    t1r = None
    outd = Path(a.out) if a.out else d / "CONNECTOME"
    if a.t1:
        from .t1seg import run_t1
        pre = sorted((d / "PREPROCESSED").glob("*_preproc.nii.gz"))[0]
        dimg = nib.load(str(pre))
        bv = np.loadtxt(str(pre).replace(".nii.gz", ".bval"))
        ref = np.asarray(dimg.dataobj, np.float32)[..., bv < 50].mean(-1)
        from .t1seg import load_t1_result
        t1r = load_t1_result(outd / "T1", tuple(names), a.subcortex or None, a.cerebellum or None, a.atlas_dir) \
            if a.resume and (outd / "T1" / "t1.json").exists() else None
        t1r = t1r or run_t1(a.t1, outd / "T1", dwi_ref=ref, dwi_ref_affine=dimg.affine, atlases=tuple(names),
                     subcortex=a.subcortex or None, cerebellum=a.cerebellum or None, atlas_directory=a.atlas_dir,
                     cortex_source=a.cortex_source, freesurfer_dir=a.freesurfer_dir,
                     log=stamped(lambda m: print(m, file=sys.stderr)))
    gmf = d / "FOD" / f"{st}_gm.nii.gz"
    s = run_connectome(fod[0], gmf if gmf.exists() else None, d / "FOD" / f"{st}_csf.nii.gz",
                       d / "FOD" / f"{st}_peaks.nii.gz", tens / f"{st}_mask.nii.gz", reg,
                       outd, atlases=names, subcortex=a.subcortex or None, t1_result=t1r, resume=a.resume,
                       cerebellum=a.cerebellum or None, n_tracts=a.streamlines, maps=maps,
                       atlas_directory=a.atlas_dir, log=stamped(lambda m: print(m, file=sys.stderr)))
    print(json.dumps({k: v for k, v in s.items() if k != "parameters"}, indent=2, default=float))
    return 0

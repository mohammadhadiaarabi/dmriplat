"""Markov tractography workflow: exact bundle densities, density-weighted tract profiles and a
seed-free connectome on a subject's FODs (see ``dmriplat.markov`` for the method).

Inputs come from earlier dmriplat steps: the CSD FODs and mask; tissue roles from the T1 5TT
(connectome T1 route), else the diffusion tissue map, else FA/MD; bundle definitions from
TractSeg (mask + streamlines tracked inside it, as the tract-profile step makes them) and/or
AutoTrack (its recognised bundles); parcellations from the connectome step.

Outputs (``MARKOV/``):
  <source>/densities/<bundle>_density.nii.gz   expected visits of bundle streamlines per voxel
  <source>/densities/<bundle>_endpoints.nii.gz expected endpoints per voxel
  <source>/bundles.tsv                         expected streamlines, length, volume, agreement
                                               with the reference streamlines
  <source>/profiles.tsv, profiles_<map>.csv    density-weighted tract profiles (100 nodes)
  <source>/cores.json, densities.png, tract_profiles.png
  connectome/<atlas>/connectome_markov.txt     expected streamlines between parcels
  markov.json
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import nibabel as nib
import numpy as np

from . import markov as mk

LOW_WEIGHT = 0.05      # nodes with less than this fraction of the mean node weight: ok = 0


def tissue_roles(out_dir: Path, mask: np.ndarray, affine: np.ndarray, *, five_tt=None, tissues=None, fa=None, md=None,
                 log=print) -> tuple[np.ndarray, str]:
    """Voxel roles on the FOD grid from the best tissue source available."""
    if five_tt and Path(five_tt).exists():
        img = nib.load(str(five_tt))
        t = mk.tissues_on_grid(np.asarray(img.dataobj, np.float32), img.affine, mask.shape, affine)
        return mk.roles_from_tissues(t, mask), "T1 five-tissue segmentation"
    if tissues and Path(tissues).exists():
        t = np.asarray(nib.load(str(tissues)).dataobj, np.float32)
        return mk.roles_from_tissues(t, mask), "diffusion tissue map (3-tissue CSD)"
    if fa and Path(fa).exists():
        f = np.asarray(nib.load(str(fa)).dataobj, np.float32)
        m = np.asarray(nib.load(str(md)).dataobj, np.float32) if md and Path(md).exists() else None
        log("  [NOTE] no tissue segmentation: white matter from FA > 0.2 (add a T1 for anatomical tissues)")
        return mk.roles_from_fa(f, mask, m), "FA/MD thresholds"
    raise ValueError("Markov tractography needs tissues: a T1 (connectome T1 route), 3-tissue CSD or an FA map")


def _bundle_sources(tractseg_dir=None, autotrack_dir=None, tractometry_dir=None, peaks_path=None, mask=None,
                    affine=None, log=print):
    """name → (callable giving the reference streamlines, region mask or None)."""
    from .tracking import load_streamlines
    src = {}
    if tractseg_dir and (Path(tractseg_dir) / "bundle_segmentations.nii.gz").exists():
        td = Path(tractseg_dir)
        seg = np.asarray(nib.load(str(td / "bundle_segmentations.nii.gz")).dataobj)
        names = (td / "bundle_names.txt").read_text(encoding="utf-8").split()
        cache = Path(tractometry_dir) / "bundles" if tractometry_dir else None
        vec = met = thr = None
        if peaks_path:
            from .tracking import default_threshold
            pk = nib.load(str(peaks_path))
            vec = np.asarray(pk.dataobj, np.float32)
            vec = vec.reshape(vec.shape[:3] + (-1, 3))
            met = np.linalg.norm(np.nan_to_num(vec), axis=-1)
            thr = 0.3 * default_threshold(met[..., 0], mask, 0.6)

        def get(i, name):
            f = cache / f"{name}.tck" if cache else None
            if f is not None and f.exists():
                return load_streamlines(f)
            if vec is None:
                return []
            from .tractometry import bundle_streamlines_from_mask
            s = bundle_streamlines_from_mask(vec, met, mask, affine, seg[..., i] > 0, thr, 2000)
            if f is not None:
                from .tracking import save_streamlines
                f.parent.mkdir(parents=True, exist_ok=True)
                save_streamlines(s, f)
            return s
        for i, name in enumerate(names):
            if seg[..., i].any():
                src[name] = (lambda i=i, name=name: get(i, name), seg[..., i] > 0)
    if autotrack_dir:
        for f in sorted(Path(autotrack_dir).glob("*.tck")):
            src[f.stem] = (lambda f=f: load_streamlines(f), None)
    return src


def _streamline_voxels(streams, affine, shape):
    return mk._voxels(np.concatenate([np.asarray(s) for s in streams]), affine, shape) if streams else np.zeros(shape, bool)


def run_bundles(out_dir, fod, affine, roles, sources: dict, maps: dict, *, to_mni=None, angle_deg: float = 35.0,
                bundles=None, n_nodes: int = 100, log=print) -> dict:
    out = Path(out_dir)
    (out / "densities").mkdir(parents=True, exist_ok=True)
    mask = roles != mk.OUTSIDE
    M = {}
    for k, p in maps.items():
        img = nib.load(str(p))
        a = np.asarray(img.dataobj, np.float32)
        M[k] = (a[..., 0] if a.ndim == 4 else a, img.affine)
    rows, prof_rows, cores, summary = [], [], {}, {}
    for name, (get, region) in sources.items():
        if bundles and name not in bundles:
            continue
        s = [np.asarray(x, float) for x in get() if len(x) > 2]
        # Without a mask (AutoTrack) the corridor is only the reference streamlines' voxels: widen it
        # and the end regions by two voxels, not one (PIOP2, CST_left from 80 streamlines: 2.6 →
        # 18 expected streamlines, Dice 0.57 → 0.52; with one voxel, AutoTrack-based bundles were
        # near-empty in the 0.17.0 field test).
        wide = 1 if region is not None else 2
        bd = mk.bundle_from_streamlines(name, s, affine, roles.shape, mask, to_mni=to_mni, region=region,
                                        corridor_vox=wide, end_vox=wide)
        if bd is None:
            summary[name] = {"status": f"no bundle definition ({len(s)} reference streamlines)"}
            log(f"  {name}: skipped ({len(s)} reference streamlines)")
            continue
        try:
            r = mk.solve_bundle(fod, affine, roles, bd, angle_deg=angle_deg, maps=M, n_nodes=n_nodes, log=log)
        except ValueError as exc:
            summary[name] = {"status": str(exc)}
            log(f"  {name}: skipped ({exc})")
            continue
        nib.save(nib.Nifti1Image(r["density"].astype(np.float32), affine), str(out / "densities" / f"{name}_density.nii.gz"))
        nib.save(nib.Nifti1Image(r["endpoints"].astype(np.float32), affine),
                 str(out / "densities" / f"{name}_endpoints.nii.gz"))
        d = r["density"]
        ref = _streamline_voxels(s, affine, roles.shape)
        mk_ = d > 1e-2 * d.max() if d.max() > 0 else np.zeros_like(ref)
        dice = float(2 * (mk_ & ref).sum() / max(mk_.sum() + ref.sum(), 1))
        row = {"expected_streamlines": round(r["expected_streamlines"], 2),
               "per_seed_voxel": round(r["expected_streamlines_per_seed"], 5), "seed_voxels": r["seed_voxels"],
               "mean_length_mm": round(r.get("mean_length_mm", float("nan")), 1),
               "volume_ml": round(r.get("volume_ml", 0.0), 2), "dice_with_reference": round(dice, 3),
               "reference_streamlines": len(s), "solver_iterations": r["solver"].get("iterations"),
               "states": r["chain"]["states"], "seconds": r["seconds"]}
        summary[name] = row
        if "core" in r:
            cores[name] = np.round(r["core"], 2).tolist()
        if "profiles" in r:
            wgt = r["profiles"]["_weight"]
            ok = wgt >= LOW_WEIGHT * max(wgt.mean(), 1e-300)
            row["low_weight_nodes"] = int((~ok).sum())
            for k, v in r["profiles"].items():
                if k == "_weight":
                    continue
                for j in range(n_nodes):
                    prof_rows.append((name, j, k, v[j], wgt[j], int(ok[j] and np.isfinite(v[j]))))
        rows.append(name)
    flags = flag_markov(summary)
    for name, why in flags.items():
        summary[name]["flag"] = "; ".join(why)
    if flags:
        log(f"  [WARNING] {len(flags)} Markov bundle(s) to check before use: "
            + "; ".join(f"{b} ({', '.join(w)})" for b, w in flags.items()))
    with open(out / "bundles.tsv", "w", encoding="utf-8") as f:
        cols = ["flag", "expected_streamlines", "per_seed_voxel", "seed_voxels", "mean_length_mm", "volume_ml",
                "dice_with_reference", "reference_streamlines", "low_weight_nodes", "solver_iterations", "seconds"]
        f.write("bundle\t" + "\t".join(cols) + "\n")
        for name in rows:
            f.write(name + "\t" + "\t".join(str(summary[name].get(c, "")) for c in cols) + "\n")
    with open(out / "profiles.tsv", "w", encoding="utf-8") as f:
        f.write("bundle\tnode\tmetric\tvalue\tweight\tok\n")
        for b, j, k, v, w, ok in prof_rows:
            f.write(f"{b}\t{j}\t{k}\t{'' if not np.isfinite(v) else f'{v:.6g}'}\t{w:.4g}\t{ok}\n")
    for k in M:
        with open(out / f"profiles_{k}.csv", "w", encoding="utf-8") as f:
            f.write("bundle," + ",".join(f"n{j}" for j in range(n_nodes)) + "\n")
            for name in rows:
                v = {r_[1]: r_[3] for r_ in prof_rows if r_[0] == name and r_[2] == k}
                if v:
                    f.write(name + "," + ",".join("" if not np.isfinite(v[j]) else f"{v[j]:.6g}" for j in range(n_nodes)) + "\n")
    (out / "cores.json").write_text(json.dumps({"cores_world_mm": cores}) + "\n", encoding="utf-8")
    try:
        from .tractometry import figure
        if prof_rows:
            figure(out, title=f"Markov tract profiles ({out.name}), density-weighted")
        collage(out, rows, affine, title=f" ({out.name})")
    except Exception as exc:
        log(f"  (figures skipped: {exc})")
    return summary


def _counterpart(name: str):
    for x, y in (("_left", "_right"), ("_right", "_left"), ("_L", "_R"), ("_R", "_L")):
        if name.endswith(x):
            return name[: -len(x)] + y
    if len(name) > 2 and name[-1] in "LR" and name[-2].islower():          # AutoTrack: …FasciculusL
        return name[:-1] + ("R" if name[-1] == "L" else "L")
    return None


def flag_markov(summary: dict, min_streamlines: float = 5.0, min_dice: float = 0.25, max_low_nodes: int = 40,
                min_side_ratio: float = 0.2) -> dict:
    """Markov bundles to check before use: name → reasons. Flagged when the expected number of
    bundle streamlines is under ``min_streamlines`` (per one seed per white-matter voxel), the
    density agrees poorly with the reference streamlines (Dice < ``min_dice``), more than
    ``max_low_nodes`` of the 100 profile nodes carry too little weight, or the bundle has under
    ``min_side_ratio`` × the expected streamlines of its other-hemisphere counterpart."""
    rows = {k: v for k, v in summary.items() if "expected_streamlines" in v}
    out = {}
    for name, r in rows.items():
        why = []
        if r["expected_streamlines"] < min_streamlines:
            why.append(f"{r['expected_streamlines']:.1f} expected streamlines")
        if r.get("dice_with_reference", 1) < min_dice:
            why.append(f"Dice {r['dice_with_reference']:.2f} with the reference")
        if r.get("low_weight_nodes", 0) > max_low_nodes:
            why.append(f"{r['low_weight_nodes']} of 100 profile nodes with little weight")
        c = _counterpart(name)
        if c in rows and r["expected_streamlines"] < min_side_ratio * rows[c]["expected_streamlines"]:
            why.append(f"{r['expected_streamlines']:.0f} vs {rows[c]['expected_streamlines']:.0f} in {c}")
        if why:
            out[name] = why
    return out


def collage(out_dir, names, affine, per_row: int = 3, title: str = "") -> Path | None:
    """Every bundle's density as sagittal, coronal and axial maximum-intensity projections (log scale)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(out_dir)
    names = [n for n in names if (out / "densities" / f"{n}_density.nii.gz").exists()]
    if not names:
        return None
    nrow = int(np.ceil(len(names) / per_row))
    fig, ax = plt.subplots(nrow, per_row * 3, figsize=(per_row * 3 * 2.0, nrow * 2.4 + 0.6), squeeze=False)
    for a in ax.ravel():
        a.axis("off")
    for i, n in enumerate(names):
        img = nib.as_closest_canonical(nib.load(str(out / "densities" / f"{n}_density.nii.gz")))
        d = np.asarray(img.dataobj, np.float32)
        lg = np.log10(np.maximum(d / max(d.max(), 1e-30), 1e-3))
        r, c = divmod(i, per_row)
        for j, axis in enumerate((0, 1, 2)):
            a = ax[r, c * 3 + j]
            a.imshow(lg.max(axis).T, origin="lower", cmap="magma", vmin=-3, vmax=0, interpolation="nearest")
            if j == 1:
                import textwrap
                a.set_title("\n".join(textwrap.wrap(n.replace("_", " "), 34)), fontsize=7)
    fig.suptitle(f"Markov bundle densities{title} (maximum-intensity projections, log scale from 10⁻³ of the peak)",
                 fontsize=9)
    fig.tight_layout()
    f = out / "densities.png"
    fig.savefig(f, dpi=110)
    plt.close(fig)
    return f


def run_connectomes(out_dir, fod, affine, roles, atlases: dict, *, angle_deg: float = 35.0, sift2_dirs: dict | None = None,
                    min_edge: float = 1.0, log=print) -> dict:
    """``atlases``: name → (labels, label_affine, nodes list of dicts with 'name')."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    log("  whole-brain chain")
    ch = mk.build_chain(fod, affine, roles, angle_deg=angle_deg, log=log)
    seeds = mk.interface_seeds(ch, roles)
    res = {"chain": ch.info}
    for name, (lab, laff, nodes) in atlases.items():
        d = out / name
        d.mkdir(exist_ok=True)
        al = mk.labels_on_absorbers(ch, lab, laff)
        n = len(nodes) if nodes else int(lab.max())
        log(f"  {name}: {n} parcels")
        C, info = mk.connectome(ch, al, n, seeds, log=log)
        np.savetxt(d / "connectome_markov.txt", C, fmt="%.6g")
        # Every pair of parcels gets some probability: keep edges with at least `min_edge` expected
        # streamlines for graph measures (0.17.0 field test: all 10,153 pairs non-zero, 4,096 in SIFT2;
        # the pairs absent from SIFT2 carried 4.4 % of the weight, mostly below 1).
        Ct = np.where(C >= min_edge, C, 0.0)
        np.fill_diagonal(Ct, 0)
        np.savetxt(d / "connectome_markov_thresholded.txt", Ct, fmt="%.6g")
        iu0 = np.triu_indices(len(C), 1)
        info["threshold_expected_streamlines"] = min_edge
        info["edges_all"] = int((C[iu0] > 0).sum())
        info["edges_after_threshold"] = int((Ct[iu0] > 0).sum())
        info["density_after_threshold"] = round(float((Ct[iu0] > 0).mean()), 4)
        info["weight_kept_after_threshold"] = round(float(Ct[iu0].sum() / max(C[iu0].sum(), 1e-300)), 4)
        try:
            from .connectome import graph_measures
            g = graph_measures(Ct)
            info["graph"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in g.items()
                             if k in ("density", "characteristic_path_length", "global_efficiency",
                                      "mean_clustering", "modularity_Q", "n_modules")}
            (d / "graph_measures.json").write_text(json.dumps({**g, "matrix": "connectome_markov_thresholded.txt"},
                                                              indent=2, default=lambda o: np.asarray(o).tolist()) + "\n", encoding="utf-8")
        except Exception as exc:                       # graph measures are a convenience
            info["graph"] = f"not computed: {exc}"
        if nodes:
            (d / "nodes.tsv").write_text("index\tname\n" + "\n".join(f"{i + 1}\t{nd.get('name', i + 1)}"
                                                                    for i, nd in enumerate(nodes)) + "\n", encoding="utf-8")
        sw = C.sum(1)
        info["parcels_without_connections"] = int((sw <= 0).sum())
        sd = (sift2_dirs or {}).get(name)
        if sd and (Path(sd) / "connectome_sift2.txt").exists():
            S = np.loadtxt(Path(sd) / "connectome_sift2.txt")
            if S.shape == C.shape:
                iu = np.triu_indices(n, 1)
                both = (S[iu] > 0) & (C[iu] > 0)
                if both.sum() > 10:
                    info["log_weight_r_with_sift2"] = round(float(np.corrcoef(np.log(S[iu][both]), np.log(C[iu][both]))[0, 1]), 3)
                info["edges_sift2"] = int((S[iu] > 0).sum())
                info["density_sift2"] = round(float((S[iu] > 0).mean()), 4)
                compare_figure(d / "markov_vs_sift2.png", S, C, min_edge, name)
        (d / "markov_connectome.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        res[name] = info
        log(f"  {name}: {info['fraction_of_seeds_connecting'] * 100:.1f}% of interface seeds connect two parcels"
            + (f"; log-weight correlation with the SIFT2 connectome r = {info['log_weight_r_with_sift2']}"
               if "log_weight_r_with_sift2" in info else "") + f" ({info['seconds']} s)")
    return res


def compare_figure(png, S, C, min_edge, name) -> None:
    """SIFT2 and Markov matrices (log10) side by side and a scatter of their upper triangles."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(C)
    iu = np.triu_indices(n, 1)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.8))
    for a, M, ttl in ((ax[0], S, "SIFT2 (log10)"), (ax[1], C, "Markov expected streamlines (log10)")):
        pos = M[M > 0]
        lo = np.log10(pos.min()) if pos.size else 0
        L = np.where(M > 0, np.log10(np.where(M > 0, M, 1)), np.nan)
        a.imshow(L, cmap="viridis", interpolation="nearest", vmin=max(lo, np.nanpercentile(L, 2) if pos.size else 0))
        a.set_title(ttl, fontsize=9)
        a.tick_params(labelsize=6)
    s, c = S[iu], C[iu]
    both, only_m = (s > 0) & (c > 0), (s <= 0) & (c > 0)
    ax[2].scatter(np.log10(s[both]), np.log10(c[both]), s=3, alpha=0.4, label="edge in both")
    if only_m.any():
        lo = np.log10(s[s > 0].min()) - 0.3 if (s > 0).any() else 0
        ax[2].scatter(np.full(only_m.sum(), lo), np.log10(c[only_m]), s=3, alpha=0.4, color="tab:orange",
                      label="not in SIFT2 (plotted at left)")
    ax[2].axhline(np.log10(min_edge), color="k", lw=0.8, ls="--", label=f"threshold {min_edge:g}")
    r = np.corrcoef(np.log10(s[both]), np.log10(c[both]))[0, 1] if both.sum() > 2 else float("nan")
    ax[2].set_xlabel("SIFT2 weight (log10)")
    ax[2].set_ylabel("Markov expected streamlines (log10)")
    ax[2].set_title(f"{name}: r = {r:.2f} on shared edges", fontsize=9)
    ax[2].legend(fontsize=7, markerscale=3)
    fig.tight_layout()
    fig.savefig(str(png), dpi=110)
    plt.close(fig)


def run_markov(out_dir, fod_path, mask_path, *, five_tt=None, tissues=None, fa=None, md=None, tractseg_dir=None,
               autotrack_dir=None, tractometry_dirs: dict | None = None, peaks_path=None, maps: dict | None = None,
               to_mni=None, connectome_atlases: dict | None = None, sift2_dirs: dict | None = None,
               angle_deg: float = 35.0, bundles=None, log=print) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    fimg = nib.load(str(fod_path))
    fod = np.asarray(fimg.dataobj, np.float32)
    aff = fimg.affine
    mask = np.asarray(nib.load(str(mask_path)).dataobj) > 0
    roles, tsrc = tissue_roles(out, mask, aff, five_tt=five_tt, tissues=tissues, fa=fa, md=md, log=log)
    nib.save(nib.Nifti1Image(roles.astype(np.int8), aff), str(out / "tissue_roles.nii.gz"))
    log(f"  tissues: {tsrc} (white matter {int((roles == mk.WM).sum())} voxels)")
    rep = {"tissues": tsrc, "angle_deg": angle_deg, "sources": {},
           "method": "absorbing Markov chain on (voxel, 26 direction classes), doubleODF transitions, exact "
                     "expectations by linear solves; after MPAT (Kruper, rokemlab, BSD-2-Clause), "
                     "independent implementation with a single-hop voxel geometry"}
    tdirs = tractometry_dirs or {}
    for kind, d in (("tractseg", tractseg_dir), ("autotrack", autotrack_dir)):
        if not d:
            continue
        src = _bundle_sources(tractseg_dir=d if kind == "tractseg" else None,
                              autotrack_dir=d if kind == "autotrack" else None,
                              tractometry_dir=tdirs.get(kind), peaks_path=peaks_path, mask=mask, affine=aff, log=log)
        if not src:
            continue
        log(f"── Markov bundles ({kind}: {len(src)} bundles)")
        tm = to_mni
        if tm is None and (Path(d) / "subject_to_MNI_world.txt").exists():
            tm = np.loadtxt(Path(d) / "subject_to_MNI_world.txt")
        rep["sources"][kind] = run_bundles(out / kind, fod, aff, roles, src, maps or {}, to_mni=tm,
                                           angle_deg=angle_deg, bundles=bundles, log=log)
    if connectome_atlases:
        log("── Markov connectome")
        rep["connectome"] = run_connectomes(out / "connectome", fod, aff, roles, connectome_atlases,
                                            angle_deg=angle_deg, sift2_dirs=sift2_dirs, log=log)
    rep["minutes"] = round((time.time() - t0) / 60, 1)
    (out / "markov.json").write_text(json.dumps(rep, indent=2, default=str) + "\n", encoding="utf-8")
    return rep


def main(argv=None) -> int:
    import argparse
    p = argparse.ArgumentParser(
        prog="dmri-markov",
        description="Markov (absorbing-chain) tractography on a dmriplat result folder: exact bundle densities "
                    "and density-weighted tract profiles for TractSeg / AutoTrack bundles, and a seed-free "
                    "connectome. After MPAT (rokemlab); independent implementation.")
    p.add_argument("results", help="dmriplat output folder of one subject (with FOD/, TENSOR/, TRACTSEG/…)")
    p.add_argument("-o", "--out", help="output folder (default: <results>/MARKOV)")
    p.add_argument("--bundles", help="comma list of bundle names (default: all)")
    p.add_argument("--connectome", default="", help="comma list of connectome atlases to compute (from "
                                                    "<results>/CONNECTOME), e.g. schaefer-100-7; empty: none")
    p.add_argument("--angle", type=float, default=35.0, help="maximum turn per one-voxel hop (degrees)")
    a = p.parse_args(argv)
    res = Path(a.results)
    kw = discover(res, connectome=[x for x in a.connectome.split(",") if x])
    run_markov(Path(a.out) if a.out else res / "MARKOV", angle_deg=a.angle,
               bundles=[x for x in (a.bundles or "").split(",") if x] or None, **kw)
    return 0


def discover(res: Path, connectome=()) -> dict:
    """Inputs of run_markov found in a dmriplat result folder."""
    from .tractometry import find_maps
    fod = next(iter(sorted((res / "FOD").glob("*_wmfod.nii.gz"))), None)
    if fod is None:
        raise ValueError(f"no FODs in {res / 'FOD'} (Markov tractography needs --recon csd)")
    stem = fod.name[: -len("_wmfod.nii.gz")]
    kw = {"fod_path": fod, "mask_path": res / "FOD" / f"{stem}_mask.nii.gz",
          "five_tt": res / "CONNECTOME" / "T1" / "T1w_5tt_space-dwi.nii.gz",
          "tissues": res / "CONNECTOME" / "tissues_cGM-sGM-WM-CSF.nii.gz",
          "peaks_path": res / "FOD" / f"{stem}_peaks.nii.gz",
          "maps": find_maps([res / "TENSOR", res / "MICRO"])}
    fa = next(iter(sorted((res / "TENSOR").glob("*_FA.nii.gz"))), None)
    md = next(iter(sorted((res / "TENSOR").glob("*_MD.nii.gz"))), None)
    kw["fa"], kw["md"] = fa, md
    if (res / "TRACTSEG" / "csd" / "bundle_segmentations.nii.gz").exists():
        kw["tractseg_dir"] = res / "TRACTSEG" / "csd"
    if (res / "AUTOTRACK" / "csd").exists():
        kw["autotrack_dir"] = res / "AUTOTRACK" / "csd"
    elif (res / "AUTOTRACK" / "gqi").exists():
        kw["autotrack_dir"] = res / "AUTOTRACK" / "gqi"
    kw["tractometry_dirs"] = {"tractseg": res / "TRACTOMETRY" / "tractseg_csd"}
    atl, sd = {}, {}
    for name in connectome:
        f1 = res / "CONNECTOME" / "T1" / f"T1w_atlas-{name}_space-dwi.nii.gz"
        f2 = res / "CONNECTOME" / f"atlas-{name}_dseg.nii.gz"
        f = f1 if f1.exists() else f2
        if not f.exists():
            raise ValueError(f"no parcellation for {name} in {res / 'CONNECTOME'} (run the connectome step first)")
        img = nib.load(str(f))
        nodes = []
        nt = res / "CONNECTOME" / name / "nodes.tsv"
        if nt.exists():
            nodes = [{"name": ln.split("\t")[1]} for ln in nt.read_text(encoding="utf-8").splitlines()[1:] if ln.strip()]
        atl[name] = (np.asarray(img.dataobj).astype(np.int32), img.affine, nodes)
        sd[name] = res / "CONNECTOME" / name
    kw["connectome_atlases"] = atl or None
    kw["sift2_dirs"] = sd
    return kw

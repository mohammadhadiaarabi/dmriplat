"""dmri-advise: what this acquisition supports, and the settings that suit it.

From the gradient table (shells, directions per shell, b-values), the image header (voxel
size, coverage) and what else was supplied (reverse phase-encoded scan, field map, T1), this
module tells the user, in plain words:

* what kind of acquisition it is: DTI-only, single-shell HARDI, multi-shell, or a Cartesian /
  many-b scheme (DSI-like);
* which models and analyses the data support, which are possible with caveats, and which are
  not possible, with the reason;
* which pipeline options to switch on (`recommended`), in the same keys as the GUI's simple
  options, so the GUI can apply them with one click;
* what to change in the next acquisition, when something limits the analysis.

The thresholds are conventions from the literature, not hard limits:

* DTI: ≥ 6 directions at b ≤ 1500 s/mm²; ≥ 30 for orientation-invariant estimates (Jones 2004).
* Spherical harmonics of order l need (l+1)(l+2)/2 directions: 6 for l2, 15 for l4, 28 for l6,
  45 for l8 (Tournier 2013). CSD angular contrast improves with b (≥ 2000–3000 preferred;
  b ≈ 1000 works with lower contrast).
* Three-tissue CSD needs b0 + two shells (Jeurissen 2014); one shell gives two tissues.
* NODDI needs ≥ 2 non-zero shells (Zhang 2012; typically ≈ 700–1000 + 2000–3000).
* DKI needs ≥ 2 non-zero shells reaching b ≈ 2000–3000, ≥ 15 directions (Jensen 2005).
* Free-water DTI: multi-shell (Hoy 2014) is well posed; single shell (Pasternak 2009) relies on
  spatial regularisation and is experimental.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

GOOD, OK, CAUTION, NO, TIP = "recommended", "possible", "caution", "not possible", "tip"
_ORDER = {GOOD: 0, OK: 1, CAUTION: 2, NO: 3, TIP: 4}


def _sh_order(n_dirs: int) -> int:
    """Largest even spherical-harmonic order whose coefficient count fits in n directions."""
    lmax = 0
    while (lmax + 3) * (lmax + 4) // 2 <= n_dirs:
        lmax += 2
    return lmax


def _unique_dirs(v: np.ndarray, tol_deg: float = 3.0) -> np.ndarray:
    """Directions with antipodal and near-duplicates removed."""
    v = v[np.linalg.norm(v, axis=1) > 0.5]
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    keep = []
    c = np.cos(np.radians(tol_deg))
    for x in v:
        if not keep or (np.abs(np.asarray(keep) @ x) < c).all():
            keep.append(x)
    return np.asarray(keep) if keep else np.zeros((0, 3))


def _largest_gap_deg(u: np.ndarray, n: int = 2000) -> float:
    """Largest angle from any direction on the sphere to the nearest sampled direction (antipodal
    symmetry assumed): ≈ 20° for 30 well-spread directions, ≈ 15° for 60."""
    if len(u) == 0:
        return 90.0
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - i / n)                      # upper hemisphere, Fibonacci spiral
    th = np.pi * (1 + 5 ** 0.5) * i
    s = np.column_stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)])
    return float(np.degrees(np.arccos(np.clip(np.abs(s @ u.T).max(1), 0, 1))).max())


def describe_shells(bvals, bvecs, b0_threshold: float = 50.0, tolerance: float = 100.0) -> dict:
    b = np.asarray(bvals, float)
    g = np.asarray(bvecs, float)
    if g.shape[0] == 3 and g.shape[1] != 3:
        g = g.T
    is_b0 = b <= b0_threshold
    shells = []
    for idx in np.argsort(b[~is_b0], kind="stable"):
        j = np.flatnonzero(~is_b0)[idx]
        if shells and b[j] - shells[-1]["_b"][0] <= tolerance:
            shells[-1]["_b"].append(b[j])
            shells[-1]["_i"].append(j)
        else:
            shells.append({"_b": [b[j]], "_i": [j]})
    out = []
    for s in shells:
        u = _unique_dirs(g[s["_i"]])
        out.append({"b": float(round(np.mean(s["_b"]) / 10) * 10), "volumes": len(s["_i"]),
                    "directions": int(len(u)), "sh_order": _sh_order(len(u)),
                    "largest_gap_deg": round(_largest_gap_deg(u), 1)})
    return {"b0": int(is_b0.sum()), "shells": out, "volumes": int(len(b)), "max_b": float(b.max()) if len(b) else 0.0}


def classify(desc: dict) -> str:
    sh = desc["shells"]
    if len(sh) >= 8 or (len(sh) >= 6 and np.median([s["volumes"] for s in sh]) < 20):
        return "cartesian"                         # DSI / many b-values with few directions each
    if not sh:
        return "none"
    if len(sh) == 1:
        return "dti" if sh[0]["directions"] < 15 else "single-shell"
    return "multi-shell"


SCHEME_LABEL = {"none": "no diffusion weighting", "dti": "single shell, few directions (DTI protocol)",
                "single-shell": "single-shell HARDI", "multi-shell": "multi-shell",
                "cartesian": "many b-values with few directions each (DSI-like / Cartesian q-space)"}


def advise(bvals, bvecs, *, voxel_mm=None, shape=None, has_reverse=False, has_fieldmap=False, has_t1=False,
           sidecar: dict | None = None) -> dict:
    """Advice for one acquisition. Returns {'scheme', 'label', 'summary', 'shells', 'items',
    'recommended', 'next_acquisition'}; each item is {'topic', 'level', 'text'}."""
    desc = describe_shells(bvals, bvecs)
    scheme = classify(desc)
    sh = desc["shells"]
    items, nxt = [], []
    rec = {"denoise": True, "degibbs_auto": True, "bias": True, "micro_dti": False, "micro_dki": False,
           "micro_fwdti": False, "micro_noddi": False, "csd": False, "gqi": False, "track_on": False,
           "tractseg": False, "autotrack": False, "tractometry": False, "markov": False, "connectome": False,
           "t1_guided": False, "cerebellum": False}

    def add(topic, level, text):
        items.append({"topic": topic, "level": level, "text": text})

    low = [s for s in sh if s["b"] <= 1500]
    nz = [s["b"] for s in sh]
    n_low_dirs = sum(s["directions"] for s in low)
    best = max(sh, key=lambda s: (s["directions"], s["b"])) if sh else None
    high = [s for s in sh if s["b"] >= 1800]

    # ---- the tensor
    if scheme == "none":
        add("Diffusion", NO, "No diffusion-weighted volumes: nothing to model.")
    elif scheme == "cartesian":
        add("DTI", OK, "Tensor maps from the volumes at b ≤ 1500 s/mm² (dmriplat selects them).")
        rec["micro_dti"] = True
    elif n_low_dirs >= 30:
        add("DTI", GOOD, f"{n_low_dirs} directions at b ≤ 1500 s/mm²: FA, MD, AD and RD are well estimated.")
        rec["micro_dti"] = True
    elif n_low_dirs >= 6:
        add("DTI", OK, f"{n_low_dirs} directions at b ≤ 1500 s/mm²: tensor maps are fine, but with fewer than 30 "
                        "directions FA depends slightly on how the head is oriented (Jones 2004).")
        rec["micro_dti"] = True
    elif sh:
        add("DTI", CAUTION, f"No shell at or below 1500 s/mm² (lowest b = {sh[0]['b']:g}): the tensor is fitted to "
                             "the lowest shell, where non-Gaussian diffusion lowers MD and changes FA. Compare "
                             "values only with data acquired the same way.")
        rec["micro_dti"] = True

    # ---- fibre orientations
    if best is not None and scheme != "cartesian":
        lo = best["sh_order"]
        if scheme == "multi-shell":
            n_tis = 3
            add("Fibre orientations (CSD)", GOOD,
                f"Multi-shell: three-tissue CSD (white matter, grey matter, CSF; Jeurissen 2014), spherical "
                f"harmonics up to order {min(lo, 8)} from {best['directions']} directions at b = {best['b']:g}. Crossing "
                "fibres are resolved and the tissue maps feed anatomically-constrained tractography.")
        else:
            n_tis = 2
            level = GOOD if best["b"] >= 2000 and best["directions"] >= 45 else OK if best["b"] >= 1000 and best["directions"] >= 28 else CAUTION
            why = []
            if best["b"] < 1000:
                why.append(f"b = {best['b']:g} gives little angular contrast (≥ 2000 preferred)")
            elif best["b"] < 2000:
                why.append(f"b = {best['b']:g} works, with less angular contrast than b ≥ 2000")
            if best["directions"] < 28:
                why.append(f"{best['directions']} directions limit the harmonics to order {lo} (28 needed for order 6)")
            add("Fibre orientations (CSD)", level,
                "Single shell: two-tissue CSD (white matter + CSF; no grey-matter compartment)"
                + (f" — {'; '.join(why)}." if why else f", order {min(lo, 8)} from {best['directions']} directions."))
        rec["csd"] = best["directions"] >= 15
        rec["gqi"] = True
        add("GQI", OK, "Generalized q-sampling (QA, GFA, peaks) works on any sampling scheme and gives a second "
                       "opinion on the fibre directions.")
        if lo < 4:
            add("Fibre orientations (CSD)", NO, f"{best['directions']} unique directions: too few for orientation "
                                                 "distributions (15 needed for order 4). Use DTI tractography only.")
            rec["csd"] = False
    elif scheme == "cartesian":
        add("Fibre orientations", GOOD, "GQI is the model for this scheme: it reconstructs orientations from any "
                                        "q-space sampling. Shell-based models (CSD, NODDI, DKI) assume shells and "
                                        "are not appropriate here.")
        rec["gqi"] = True

    # ---- microstructure
    if scheme == "multi-shell":
        use = [s for s in sh if s["b"] <= 3000]
        if len(use) >= 2:
            add("NODDI", GOOD if any(s["b"] >= 1800 for s in use) else OK,
                f"Shells {', '.join(f'{s:g}' for s in nz if s <= 3000)}: neurite density (ICVF), orientation dispersion "
                "(ODI) and free water (ISO) are estimable" + ("" if any(s["b"] >= 1800 for s in use) else
                                                              "; with no shell near 2000–3000 the estimates are noisier") + ".")
            rec["micro_noddi"] = True
        if len(use) >= 2 and max(s["b"] for s in use) >= 1500 and sum(s["volumes"] for s in use) >= 15:
            add("DKI", GOOD if max(s["b"] for s in use) >= 2000 else OK,
                "Kurtosis maps (MK, AK, RK) from shells up to 3000 s/mm².")
            rec["micro_dki"] = True
        else:
            add("DKI", NO, "Kurtosis needs shells reaching b ≈ 2000–3000 s/mm² and ≥ 15 volumes.")
        add("Free-water DTI", GOOD, "Multi-shell free-water elimination (Hoy 2014): tissue FA and MD corrected for "
                                    "CSF partial volume, plus a free-water map.")
        rec["micro_fwdti"] = True
        if any(s["b"] > 3000 for s in sh):
            add("Shells above 3000", TIP, "Shells above 3000 s/mm² help CSD (angular contrast) but are left out of the "
                                          "tensor, NODDI and DKI fits, which model them poorly.")
    elif scheme in ("single-shell", "dti"):
        add("NODDI", NO, "Needs ≥ 2 non-zero shells: with one shell, neurite density and dispersion cannot be "
                         "separated.")
        add("DKI", NO, "Kurtosis is not estimable from a single shell.")
        if sh[0]["b"] <= 2000:
            add("Free-water DTI", CAUTION, "Single-shell free water (Pasternak 2009) relies on spatial regularisation: "
                                           "use it for group comparisons with care; FW-corrected MD is not written.")
            rec["micro_fwdti"] = True
        nxt.append("Add a second shell (e.g. b = 1000 + 2000–3000 s/mm², ≥ 30 directions each) to enable NODDI, DKI, "
                   "multi-shell free water and three-tissue CSD.")

    # ---- tractography, bundles, Markov
    if rec["csd"] or rec["gqi"]:
        rec["track_on"] = True
        if rec["csd"]:
            add("Bundles", GOOD if (best and best["sh_order"] >= 6) else OK,
                "TractSeg (72 bundles) and AutoTrack work on the CSD peaks" +
                ("" if best and best["sh_order"] >= 6 else "; with fewer than 28 directions the peaks are coarser"
                 " and small bundles are less reliable") + ". Tract profiles then sample every microstructure map.")
            rec.update(tractseg=True, tractometry=True)
            add("Markov tractography", OK, "Exact bundle densities and profiles from the FODs (needs TractSeg or "
                                           "AutoTrack bundles).")

    # ---- anatomy: T1, connectome, cerebellum
    if has_t1:
        if rec["csd"]:
            add("Connectome", GOOD if scheme == "multi-shell" else OK,
                "Probabilistic ACT + SIFT2 with the T1's tissue map; the subject's own Desikan–Killiany "
                "parcellation (dk-t1) and functional atlases placed on it." +
                ("" if scheme == "multi-shell" else " Single-shell FODs have no grey-matter compartment; the T1 "
                                                    "supplies the tissue boundaries."))
            rec.update(connectome=True, t1_guided=True, cerebellum=True)
            add("Cerebellum", OK, "Cerebellar lobules, functional atlases, the 19 cerebellar tracts and "
                                  "cerebello-cerebral connectomes.")
    else:
        if rec["csd"]:
            add("Connectome", CAUTION if scheme == "multi-shell" else NO,
                "No T1: " + ("connectomes are possible from the three-tissue maps, but parcellations are placed by "
                             "registering FA to a template, which is less accurate than with a T1."
                             if scheme == "multi-shell" else
                             "single-shell FODs have no grey-matter map, so there is no tissue boundary for "
                             "anatomically-constrained tracking. Add a T1."))
            rec["connectome"] = scheme == "multi-shell"
        add("Cerebellum", NO, "The cerebellum module needs a T1.")
        nxt.append("Acquire a T1-weighted image (1 mm isotropic): it enables ACT connectomes, the subject's own "
                   "parcellation, the cerebellum module and distortion correction without a reverse scan.")

    # ---- distortion correction
    if has_reverse:
        add("Distortion correction", GOOD, "A reverse phase-encoded scan is available: the field is estimated "
                                           "from the two (topup-like), with head motion between the scans modelled.")
    elif has_fieldmap:
        add("Distortion correction", GOOD, "A B0 field map is available: distortions are unwarped from it.")
    elif has_t1:
        add("Distortion correction", OK, "No reverse scan or field map: a synthetic undistorted b0 is made from "
                                         "the T1 (Synb0-DisCo). Less exact than a reverse scan.")
        nxt.append("Add a short reverse phase-encoded b0 (e.g. 3–6 volumes PA): the most reliable distortion "
                   "correction, for under a minute of scan time.")
    else:
        add("Distortion correction", CAUTION, "No reverse scan, field map or T1: EPI distortions stay in the data, "
                                              "mostly near the sinuses and temporal lobes, and registration to atlases "
                                              "is less accurate there.")
        nxt.append("Add a short reverse phase-encoded b0 (e.g. 3–6 volumes PA).")

    # ---- b0s, directions, resolution
    n_dw = sum(s["volumes"] for s in sh)
    if desc["b0"] == 0:
        add("b0 volumes", CAUTION, "No b = 0 volume: tensor and CSD fits extrapolate S0, and the drift correction "
                                   "and distortion estimate have no reference.")
    elif desc["b0"] < 2:
        add("b0 volumes", OK, "One b = 0 volume: signal drift over the scan cannot be estimated.")
        nxt.append("Interleave a b = 0 volume about every 10–15 diffusion volumes (drift correction and SNR).")
    elif n_dw / max(desc["b0"], 1) > 20:
        add("b0 volumes", OK, f"{desc['b0']} b = 0 volumes for {n_dw} diffusion volumes: drift is estimated, "
                              "but with little support.")
    for s in sh:
        if s["largest_gap_deg"] > 35 and s["directions"] >= 6 and scheme != "cartesian":
            add("Direction coverage", CAUTION, f"Shell b = {s['b']:g}: directions leave a {s['largest_gap_deg']:.0f}° "
                                               "gap on the sphere; fibres along that direction are less well "
                                               "resolved. Check the gradient table.")
    if voxel_mm is not None:
        v = float(np.max(voxel_mm[:3]))
        vol = float(np.prod(voxel_mm[:3]))
        if v > 2.5 or vol > 15:
            add("Resolution", CAUTION, f"{'×'.join(f'{x:g}' for x in voxel_mm[:3])} mm voxels: partial volume blurs "
                                       "thin bundles, the cerebellar peduncles and the cortex boundary.")
            nxt.append("Smaller voxels (2 mm isotropic or less, with multiband acceleration to keep the scan time) "
                       "for thin bundles, the cerebellum and connectomes.")
        elif v <= 2.0:
            add("Resolution", GOOD, f"{'×'.join(f'{x:g}' for x in voxel_mm[:3])} mm voxels.")
    pf = None
    if sidecar:
        from .sidecar import partial_fourier
        pf = partial_fourier(sidecar.get("PartialFourier"))
        if pf is not None and pf < 1:
            add("Gibbs ringing", TIP, f"Partial Fourier {pf:g}: Gibbs removal is switched off automatically "
                                      "(the ringing pattern differs and the standard method can blur).")
    if shape is not None and len(shape) == 4 and shape[3] != desc["volumes"]:
        add("Gradient table", NO, f"The image has {shape[3]} volumes but the table lists {desc['volumes']}: "
                                  "check that the .bval/.bvec belong to this scan.")

    items.sort(key=lambda it: _ORDER[it["level"]])
    shell_txt = ", ".join(f"b={s['b']:g}×{s['volumes']}" for s in sh)
    summary = (f"{SCHEME_LABEL[scheme].capitalize()}: {desc['b0']} b0 + {shell_txt or 'no diffusion volumes'}. "
               + {"multi-shell": "Supports three-tissue CSD, NODDI, DKI and multi-shell free water, besides DTI.",
                  "single-shell": "Supports DTI, two-tissue CSD and GQI; NODDI and DKI need a second shell.",
                  "dti": "Supports DTI; too few directions for crossing-fibre models.",
                  "cartesian": "Use GQI for orientations; DTI from the low-b volumes.",
                  "none": ""}[scheme])
    return {"scheme": scheme, "label": SCHEME_LABEL[scheme], "summary": summary, "shells": sh, "b0": desc["b0"],
            "items": items, "recommended": rec, "next_acquisition": nxt}


def advise_files(dwi, *, bval=None, bvec=None, sidecar=None, reverse=None, fieldmap=None, t1=None) -> dict:
    """Advice from file paths (reads only the image header, not the data)."""
    import nibabel as nib
    from .gradients import _read_matrix
    dwi = Path(dwi)
    stem = dwi.name[:-7] if dwi.name.endswith(".nii.gz") else dwi.stem
    bval = Path(bval) if bval else dwi.with_name(stem + ".bval")
    bvec = Path(bvec) if bvec else dwi.with_name(stem + ".bvec")
    b = _read_matrix(bval).reshape(-1)
    g = _read_matrix(bvec)
    if g.shape[0] == 3 and g.shape[1] != 3:
        g = g.T
    img = nib.load(str(dwi))
    sc = Path(sidecar) if sidecar else dwi.with_name(stem + ".json")
    meta = {}
    if sc.exists():
        try:
            meta = json.loads(sc.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            meta = {}
    return advise(b, g, voxel_mm=[float(z) for z in img.header.get_zooms()[:3]], shape=img.shape,
                  has_reverse=bool(reverse), has_fieldmap=bool(fieldmap), has_t1=bool(t1), sidecar=meta)


def format_text(a: dict) -> str:
    lines = [a["summary"], ""]
    lines.append("Shells: " + "; ".join(f"b={s['b']:g}: {s['volumes']} volumes, {s['directions']} directions "
                                        f"(harmonics to order {s['sh_order']}, largest gap {s['largest_gap_deg']}°)"
                                        for s in a["shells"]))
    lines.append("")
    for it in a["items"]:
        lines.append(f"[{it['level']:>12s}] {it['topic']}: {it['text']}")
    if a["next_acquisition"]:
        lines += ["", "For the next acquisition:"] + [f"  • {x}" for x in a["next_acquisition"]]
    on = [k for k, v in a["recommended"].items() if v]
    lines += ["", "Suggested options: " + ", ".join(on)]
    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="dmri-advise", description="What this diffusion acquisition supports "
                                "(single-shell, multi-shell, DSI-like) and the settings that suit it.")
    p.add_argument("dwi")
    p.add_argument("--bval")
    p.add_argument("--bvec")
    p.add_argument("--json", dest="sidecar", help="BIDS sidecar (default: next to the image)")
    p.add_argument("--reverse", help="reverse phase-encoded scan, if any")
    p.add_argument("--fieldmap", help="B0 field map, if any")
    p.add_argument("--t1", help="T1-weighted image, if any")
    p.add_argument("--as-json", action="store_true")
    a = p.parse_args(argv)
    r = advise_files(a.dwi, bval=a.bval, bvec=a.bvec, sidecar=a.sidecar, reverse=a.reverse, fieldmap=a.fieldmap, t1=a.t1)
    print(json.dumps(r, indent=2) if a.as_json else format_text(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())

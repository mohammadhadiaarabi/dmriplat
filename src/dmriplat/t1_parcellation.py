"""The subject's own Desikan-Killiany parcellation from the T1, without FreeSurfer.

BrainChop's MindSnap-104 network (Plis lab; ``pip install brainchop``, MIT licence, model
weights embedded, no ML framework needed, Apple Metal / CUDA / CPU) segments a T1 directly
into the 68 Desikan-Killiany cortical regions, 16 subcortical structures, cerebral and
cerebellar white matter, ventricles, brain stem and 5 corpus-callosum segments, the label
set of FreeSurfer's aparc+aseg, in seconds on a GPU. Reported Desikan-Killiany Dice on
Mindboggle-101 0.720 (SynthSeg --parc 0.714). Cite: Plis et al., Aperture Neuro 4 (2024);
Masoud et al., JOSS 8 (2023) 5098.

dmriplat calls it as an external program (like Greedy) and builds from its output:

* ``dk-t1``: the 84-node connectome parcellation used with FreeSurfer (68 cortical +
  thalamus, caudate, putamen, pallidum, hippocampus, amygdala, accumbens per side + left and
  right cerebellar cortex; MRtrix's ``fs_default`` node set), from the subject's own anatomy
  instead of a warped MNI atlas;
* its subcortical structures as the sub-cortical grey matter of the five-tissue image.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ATLAS = "dk-t1"

# MindSnap-104 output classes, in output order (brainchop-core src/models/mindsnap/colormap.json)
_DK = ["bankssts", "caudalanteriorcingulate", "caudalmiddlefrontal", "cuneus", "entorhinal", "fusiform",
       "inferiorparietal", "inferiortemporal", "isthmuscingulate", "lateraloccipital", "lateralorbitofrontal",
       "lingual", "medialorbitofrontal", "middletemporal", "parahippocampal", "paracentral", "parsopercularis",
       "parsorbitalis", "parstriangularis", "pericalcarine", "postcentral", "posteriorcingulate", "precentral",
       "precuneus", "rostralanteriorcingulate", "rostralmiddlefrontal", "superiorfrontal", "superiorparietal",
       "superiortemporal", "supramarginal", "frontalpole", "temporalpole", "transversetemporal", "insula"]
MINDSNAP_LABELS = (["BG"] + [f"ctx-lh-{n}" for n in _DK] + [f"ctx-rh-{n}" for n in _DK] + [
    "Left-Thalamus", "Right-Thalamus", "Left-Caudate", "Right-Caudate", "Left-Putamen", "Right-Putamen",
    "Left-Pallidum", "Right-Pallidum", "Left-Hippocampus", "Right-Hippocampus", "Left-Amygdala", "Right-Amygdala",
    "Left-Accumbens-area", "Right-Accumbens-area", "Left-VentralDC", "Right-VentralDC",
    "Left-Cerebral-White-Matter", "Right-Cerebral-White-Matter", "Left-Lateral-Ventricle", "Left-Inf-Lat-Vent",
    "Right-Lateral-Ventricle", "Right-Inf-Lat-Vent", "3rd-Ventricle", "4th-Ventricle", "CSF", "Brain-Stem",
    "Left-Cerebellum-White-Matter", "Right-Cerebellum-White-Matter", "Left-Cerebellum-Cortex",
    "Right-Cerebellum-Cortex", "CC_Posterior", "CC_Mid_Posterior", "CC_Central", "CC_Mid_Anterior", "CC_Anterior"])
assert len(MINDSNAP_LABELS) == 104
IDX = {n: i for i, n in enumerate(MINDSNAP_LABELS)}

_SUB = ["Thalamus", "Caudate", "Putamen", "Pallidum", "Hippocampus", "Amygdala", "Accumbens-area"]
SUBCORTICAL = [IDX[f"{s}-{x}"] for x in _SUB for s in ("Left", "Right")]
CEREBELLAR = [IDX["Left-Cerebellum-Cortex"], IDX["Right-Cerebellum-Cortex"]]
CORTICAL = list(range(1, 69))
WHITE = [IDX[n] for n in ("Left-Cerebral-White-Matter", "Right-Cerebral-White-Matter", "Left-Cerebellum-White-Matter",
                          "Right-Cerebellum-White-Matter", "Brain-Stem", "Left-VentralDC", "Right-VentralDC",
                          "CC_Posterior", "CC_Mid_Posterior", "CC_Central", "CC_Mid_Anterior", "CC_Anterior")]
FLUID = [IDX[n] for n in ("Left-Lateral-Ventricle", "Left-Inf-Lat-Vent", "Right-Lateral-Ventricle", "Right-Inf-Lat-Vent",
                          "3rd-Ventricle", "4th-Ventricle", "CSF")]


# Desikan-Killiany regions by lobe (Desikan et al. 2006), used as the node "network" for grouping
_LOBE = {}
for _l, _names in {
        "frontal": ["caudalmiddlefrontal", "lateralorbitofrontal", "medialorbitofrontal", "paracentral", "parsopercularis",
                    "parsorbitalis", "parstriangularis", "precentral", "rostralmiddlefrontal", "superiorfrontal",
                    "frontalpole"],
        "parietal": ["inferiorparietal", "postcentral", "precuneus", "superiorparietal", "supramarginal"],
        "temporal": ["bankssts", "entorhinal", "fusiform", "inferiortemporal", "middletemporal", "parahippocampal",
                     "superiortemporal", "temporalpole", "transversetemporal"],
        "occipital": ["cuneus", "lateraloccipital", "lingual", "pericalcarine"],
        "cingulate": ["caudalanteriorcingulate", "isthmuscingulate", "posteriorcingulate", "rostralanteriorcingulate"],
        "insula": ["insula"]}.items():
    for _n in _names:
        _LOBE[_n] = _l


def node_classes() -> list[int]:
    """MindSnap class of each dk-t1 node (node i + 1 ← class)."""
    return CORTICAL + SUBCORTICAL + CEREBELLAR


def nodes() -> list[dict]:
    out = []
    for c in node_classes():
        n = MINDSNAP_LABELS[c]
        if n.startswith("ctx-"):
            hemi, name, st = ("L" if n[4] == "l" else "R"), n, "cortex"
        elif "Cerebellum" in n:
            hemi, name, st = ("L" if n.startswith("Left") else "R"), n, "cerebellum"
        else:
            hemi, name, st = ("L" if n.startswith("Left") else "R"), n, "subcortex"
        net = _LOBE[n[7:]] if st == "cortex" else st
        out.append({"index": len(out) + 1, "name": name, "structure": st, "hemisphere": hemi, "network": net,
                    "atlas": ATLAS, "source_label": c})
    return out


def _command() -> list[str] | None:
    """How to run brainchop: the module in this Python, else an executable on PATH."""
    try:
        import brainchop_cli  # noqa: F401
        return [sys.executable, "-m", "brainchop"]
    except ImportError:
        pass
    import shutil
    exe = shutil.which("brainchop", path=os.pathsep.join([str(Path(sys.executable).parent), os.environ.get("PATH", "")]))
    return [exe] if exe else None


def available() -> bool:
    return os.environ.get("DMRIPLAT_NO_BRAINCHOP", "") == "" and _command() is not None


def segment(t1_path, out_path, model: str = "mindsnap", log=print) -> np.ndarray:
    """Run BrainChop on a T1 (any grid: it conforms internally and writes the labels back in the
    input grid). Returns the class volume; reuses ``out_path`` when it is newer than the T1."""
    import nibabel as nib
    out_path = Path(out_path)
    if out_path.exists() and out_path.stat().st_mtime >= Path(t1_path).stat().st_mtime:
        return np.asarray(nib.load(str(out_path)).dataobj).astype(np.int16)
    cmd = _command()
    if cmd is None:
        raise RuntimeError("BrainChop is not installed (dmri-models install brainchop, or pip install brainchop)")
    t0 = time.time()
    r = subprocess.run(cmd + [str(t1_path), "-m", model, "-o", str(out_path)], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0 or not out_path.exists():
        tail = " | ".join((r.stderr or r.stdout).strip().splitlines()[-4:])
        raise RuntimeError(f"BrainChop failed ({r.returncode}): {tail}")
    eng = next((ln.strip() for ln in (r.stdout + r.stderr).splitlines() if model in ln and ":" in ln), "")
    log(f"  BrainChop {model}: {time.time() - t0:.0f} s{(' (' + eng + ')') if eng else ''}")
    return np.asarray(nib.load(str(out_path)).dataobj).astype(np.int16)


def check(seg: np.ndarray, affine: np.ndarray) -> list[str]:
    """Plausibility of a MindSnap segmentation: left labels on the left, sensible volumes."""
    warn = []
    vox_ml = abs(np.linalg.det(affine[:3, :3])) / 1000
    ijk = np.argwhere(seg > 0)
    if not len(ijk):
        return ["BrainChop found no brain in the T1"]
    x = (ijk @ affine[:3, :3].T + affine[:3, 3])[:, 0]
    lab = seg[seg > 0]
    lw, rw = IDX["Left-Cerebral-White-Matter"], IDX["Right-Cerebral-White-Matter"]
    if (lab == lw).any() and (lab == rw).any() and x[lab == lw].mean() > x[lab == rw].mean():
        warn.append("BrainChop's left hemisphere lies to the right of its right hemisphere: the T1 header's "
                    "left-right orientation may be wrong")
    brain = float((seg > 0).sum() * vox_ml)
    if not 800 < brain < 2200:
        warn.append(f"BrainChop brain volume {brain:.0f} ml is implausible (expected 800–2200 ml)")
    missing = [MINDSNAP_LABELS[c] for c in node_classes() if not (seg == c).any()]
    if missing:
        warn.append(f"{len(missing)} parcellation region(s) not found: " + ", ".join(missing[:8]))
    return warn


def dk_labels(seg: np.ndarray) -> np.ndarray:
    """dk-t1 node labels (1…84) from a MindSnap class volume."""
    lut = np.zeros(len(MINDSNAP_LABELS), np.int32)
    for i, c in enumerate(node_classes()):
        lut[c] = i + 1
    return lut[np.clip(seg, 0, len(lut) - 1)]


def subcortical_mask(seg: np.ndarray) -> np.ndarray:
    return np.isin(seg, SUBCORTICAL)


# ----------------------------------------------------------------------------- functional parcels
# Functional atlases (Schaefer, Brainnetome, HCP-MMP…) exist only in template space. They are
# placed in the subject guided by the subject's own anatomy: the same network segments the MNI
# template, which gives the template's Desikan-Killiany regions with the identical label
# definitions; from the template, each functional parcel's share of every anatomical region is
# counted. In the subject, the functional atlas is warped as before, and every voxel of the
# subject's cortex (and subcortex, cerebellum) whose warped parcel does not occur in the
# subject's anatomical region there (under ``min_share`` of that region in the template, and
# under ``min_part`` of the parcel itself lying in it) — or
# that the warp left unlabelled — takes the nearest parcel of that region that does. Parcels
# therefore follow the subject's gyri and sulci, stay in the right hemisphere and never cross
# into an anatomically incompatible region; within a region the warp still decides the layout.

def template_segmentation(template_dir, log=print) -> tuple[np.ndarray, np.ndarray]:
    """MindSnap classes of dmriplat's MNI template T1 (computed once, cached next to it)."""
    import nibabel as nib
    td = Path(template_dir)
    f = td / "human_T1w_mindsnap.nii.gz"
    if not f.exists():
        log("  BrainChop on the MNI template (once)")
        segment(td / "human_T1w.nii.gz", f, log=log)
    img = nib.load(str(f))
    return np.asarray(img.dataobj).astype(np.int16), img.affine


def compatibility(atlas_labels: np.ndarray, atlas_affine: np.ndarray, seg_mni: np.ndarray, seg_affine: np.ndarray,
                  n_nodes: int) -> np.ndarray:
    """Voxel counts (n_nodes + 1, 104): how much of each anatomical class every atlas node
    covers in the template."""
    lab = np.asarray(atlas_labels)
    ijk = np.argwhere(lab > 0)
    w = ijk @ atlas_affine[:3, :3].T + atlas_affine[:3, 3]
    q = np.rint((w - seg_affine[:3, 3]) @ np.linalg.inv(seg_affine[:3, :3]).T).astype(int)
    ok = ((q >= 0) & (q < np.array(seg_mni.shape))).all(1)
    cls = np.zeros(len(q), np.int64)
    cls[ok] = seg_mni[tuple(q[ok].T)]
    N = np.zeros((n_nodes + 1, len(MINDSNAP_LABELS)))
    np.add.at(N, (lab[tuple(ijk.T)].astype(np.int64), cls), 1)
    return N


def guided(warped: np.ndarray, seg: np.ndarray, N: np.ndarray, voxel_mm, classes, min_share: float = 0.02,
           node_ok: np.ndarray | None = None, min_part: float = 0.1):
    """Functional labels on the subject's anatomical classes ``classes`` (see the section note).
    Returns the labels and per-voxel counts: kept, moved to a compatible parcel, filled."""
    from scipy import ndimage
    out = np.zeros(seg.shape, np.int32)
    share = N / np.maximum(N.sum(0, keepdims=True), 1)           # parcel's share of each class (template)
    frac = N / np.maximum(N.sum(1, keepdims=True), 1)            # class's share of each parcel
    allowed = (share >= min_share) | (frac >= min_part)            # small parcels (vermis) by the second
    stats = {"kept": 0, "reassigned": 0, "filled": 0}
    for c in classes:
        R = seg == c
        if not R.any():
            continue
        ok_nodes = np.flatnonzero(allowed[:, c])
        ok_nodes = ok_nodes[ok_nodes > 0]
        if node_ok is not None:
            ok_nodes = ok_nodes[node_ok[ok_nodes]]
        if not len(ok_nodes):
            continue
        sl = ndimage.find_objects(R.astype(np.int8))[0]
        Rb = R[sl]
        L = warped[sl]
        good = Rb & np.isin(L, ok_nodes)
        stats["kept"] += int(good.sum())
        bad = Rb & ~good
        if not bad.any():
            out[sl][good] = L[good]
            continue
        stats["reassigned"] += int((bad & (L > 0)).sum())
        stats["filled"] += int((bad & (L == 0)).sum())
        if good.any():
            _, ind = ndimage.distance_transform_edt(~good, sampling=voxel_mm, return_indices=True)
            fixed = L[tuple(ind[:, bad])]
        else:
            fixed = np.full(int(bad.sum()), ok_nodes[np.argmax(share[ok_nodes, c])])
        blk = out[sl]
        blk[good] = L[good]
        blk[bad] = fixed
    return out, stats


def node_classes_for(structure: str) -> list[int]:
    return {"cortex": CORTICAL, "subcortex": SUBCORTICAL, "cerebellum": CEREBELLAR}.get(structure, [])

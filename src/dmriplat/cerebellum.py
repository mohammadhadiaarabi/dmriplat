"""Cerebellum: structural and functional parcellation, cerebellar tracts and connectomes.

Parcellation (needs a T1)
-------------------------
The whole-brain warp is least accurate in the cerebellum (small, folded, close to the
tentorium and the skull base). As SUIT does (Diedrichsen 2006), the cerebellum is registered
on its own: the subject's cerebellum (BrainChop's cerebellar cortex and white matter, dilated)
is cut out of the T1 and registered (FastWarp: affine + SyN) to the cerebellum-only MNI152NLin2009cSym
template of the Diedrichsen lab collection. The atlases are then pulled through that warp and
fitted to the subject's own anatomy: cortical parcels only in BrainChop's cerebellar cortex,
left/right parcels only on their side, deep nuclei only in cerebellar white matter, and cortex
the warp left unlabelled filled from the nearest parcel of the same side.

* structural: ``lobules`` (Diedrichsen et al. 2009, 2011): 28 lobules (Schmahmann
  nomenclature, vermis separate) and the deep nuclei (dentate, interposed, fastigial);
* functional: ``mdtb10`` (King et al. 2019, task-based, 10 regions), ``buckner7`` /
  ``buckner17`` (Buckner et al. 2011, resting state, Yeo networks), ``nettekoven32`` /
  ``nettekoven68`` (Nettekoven et al. 2024, hierarchical, symmetric). Bilateral regions are
  split into left and right by the subject's hemispheres.
  Atlases: DiedrichsenLab cerebellar_atlases, CC BY 4.0.

Cerebellar tracts (needs FODs)
------------------------------
The 19 bundles of the multi-subject cerebellar tractography atlas (Carrasco Guerrero, Vidal
Barraza et al., Brain Struct Funct 231:176, 2026; github.com/natividalb/cerebellar-tract-atlas)
are tracked AutoTrack-style: each atlas bundle is mapped to the subject (template → T1 warp,
T1 → DWI), deterministic peak tracking runs inside it with randomised parameters, and
streamlines close to the bundle (Hausdorff distance, DSI Studio tolerances) and closer to it
than to any other bundle are kept. The atlas itself was built from deterministic GQI tracking
between anatomical ROIs; classifying a probabilistic whole-brain or cerebellar tractogram with
the atlas's own Guevara et al. (2012) distance (``classify``, kept for whole-brain tractograms)
found too few long cerebro-cerebellar streamlines on PIOP2 (CTC, DRTC, FPC, OPC: 0–13 of 40,000).
The atlas fibres are in FSL MNI152 coordinates (Connectomist/AIMS convention, converted here).

Connectomes
-----------
A probabilistic ACT tractogram seeded in the cerebellar white matter, brain stem and ventral
diencephalon gives the cerebellar parcels × cerebral parcels (from the T1 route) connectomes, in
total and per pathway: each streamline is assigned to the peduncle it runs through (the atlas's
SCP, MCP and ICP cores mapped to the subject) — efferent (SCP), afferent cortico-ponto-cerebellar
(MCP), spinal/brainstem (ICP). With ``buckner7`` and a Schaefer 7-network atlas the cerebellar
networks are compared with the cerebral networks they connect to: Buckner et al. defined each
cerebellar network by its functional coupling with the contralateral cerebral network of the
same name, so a structural connectome that respects that organisation puts more of each
cerebellar network's streamlines on its own network than chance.
Streamlines are inferred pathways, not synapses: cerebro-cerebellar loops are polysynaptic
(pons, thalamus), and the tractogram traces the white-matter routes between the end regions.
"""

from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

from . import t1_parcellation as tp

_DL = "https://raw.githubusercontent.com/DiedrichsenLab/cerebellar_atlases/master"
_TR = "https://raw.githubusercontent.com/natividalb/cerebellar-tract-atlas/main"
_TPL = "tpl-MNI152NLin2009cSymC/tpl-MNI152NLin2009cSymC"

ATLASES = {
    # name: (file, space, label table, kind, description)
    "lobules": ("Diedrichsen_2009/atl-Anatom_space-MNISym_dseg.nii", "MNISym", "Diedrichsen_2009/atl-Anatom.tsv",
                "structural", "lobules and deep nuclei (Diedrichsen et al. 2009, 2011)"),
    "mdtb10": ("King_2019/atl-MDTB10_space-MNI_dseg.nii", "MNI", "King_2019/atl-MDTB10.tsv",
               "functional", "multi-domain task battery, 10 regions (King et al. 2019)"),
    "buckner7": ("Buckner_2011/atl-Buckner7_space-MNI_dseg.nii", "MNI", "Buckner_2011/atl-Buckner7.tsv",
                 "functional", "resting-state networks, 7 (Buckner et al. 2011)"),
    "buckner17": ("Buckner_2011/atl-Buckner17_space-MNI_dseg.nii", "MNI", "Buckner_2011/atl-Buckner17.tsv",
                  "functional", "resting-state networks, 17 (Buckner et al. 2011)"),
    "nettekoven32": ("Nettekoven_2024/atl-NettekovenSym32_space-MNISym_dseg.nii", "MNISym",
                     "Nettekoven_2024/atl-NettekovenSym32.lut", "functional",
                     "hierarchical functional atlas, 32 regions (Nettekoven et al. 2024)"),
    "nettekoven68": ("Nettekoven_2024/atl-NettekovenSym68_space-MNISym_dseg.nii", "MNISym",
                     "Nettekoven_2024/atl-NettekovenSym68.lut", "functional",
                     "hierarchical functional atlas, 68 subregions (Nettekoven et al. 2024)"),
}
DEFAULT_ATLASES = ("lobules", "mdtb10", "buckner7", "nettekoven32")
YEO7 = ["Visual", "Somatomotor", "DorsalAttention", "VentralAttention", "Limbic", "Frontoparietal", "Default"]
_YEO7_SCHAEFER = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]
MDTB10 = ["Left-hand presses", "Right-hand presses", "Saccades", "Action observation", "Divided attention (left)",
          "Divided attention (right)", "Narrative", "Word comprehension", "Verbal fluency", "Autobiographical recall"]
NETTEKOVEN_DOMAINS = {"M": "motor", "A": "action", "D": "demand", "S": "socio-linguistic"}

BUNDLES = {
    "SCP": "superior cerebellar peduncle", "MCP": "middle cerebellar peduncle", "ICP": "inferior cerebellar peduncle",
    "CTC": "contralateral cerebello-thalamo-cortical", "DRTC": "dentato-rubro-thalamo-cortical",
    "FPC": "fronto-ponto-cerebellar", "PPC": "parieto-ponto-cerebellar", "OPC": "occipito-ponto-cerebellar",
    "CPH": "cerebello-ponto-hypothalamic", "PAG": "periaqueductal grey–cerebellar", "SPNC": "dorsal spinocerebellar"}
BUNDLE_FILES = ["CPH_L", "CPH_R", "CTC_L", "CTC_R", "DRTC_L", "DRTC_R", "FPC_L", "FPC_R", "ICP_L", "ICP_R", "MCP",
                "OPC_L", "OPC_R", "PAG", "PPC_L", "PPC_R", "SCP", "SPNC_L", "SPNC_R"]
PATHWAYS = {"efferent": ["SCP", "DRTC", "CTC"], "afferent_corticopontine": ["MCP", "FPC", "PPC", "OPC"],
            "spinal_brainstem": ["ICP", "SPNC"], "limbic_autonomic": ["CPH", "PAG"]}
CEREBELLUM_CLASSES = [tp.IDX[n] for n in ("Left-Cerebellum-White-Matter", "Right-Cerebellum-White-Matter",
                                          "Left-Cerebellum-Cortex", "Right-Cerebellum-Cortex")]
CORTEX_L, CORTEX_R = tp.IDX["Left-Cerebellum-Cortex"], tp.IDX["Right-Cerebellum-Cortex"]
WM_L, WM_R = tp.IDX["Left-Cerebellum-White-Matter"], tp.IDX["Right-Cerebellum-White-Matter"]
SEED_CLASSES = [WM_L, WM_R, tp.IDX["Brain-Stem"], tp.IDX["Left-VentralDC"], tp.IDX["Right-VentralDC"]]

NOTICE = ("Cerebellar atlases: DiedrichsenLab cerebellar_atlases (github.com/DiedrichsenLab/cerebellar_atlases), "
          "CC BY 4.0. Cite Diedrichsen et al. 2009 (NeuroImage 46:39) and 2011 (NeuroImage 54:1786); King et al. 2019 "
          "(Nat Neurosci 22:1371); Buckner et al. 2011 (J Neurophysiol 106:2322); Nettekoven et al. 2024 (Nat Commun "
          "15:8376).\nCerebellar tract atlas: Carrasco Guerrero, Vidal Barraza, Riquelme, Castelló, Yang, Bendersky, "
          "Hernández, Guevara (2026) A multi-subject tractography atlas of human cerebellar connections. Brain Struct "
          "Funct 231:176, doi:10.1007/s00429-026-03209-2; github.com/natividalb/cerebellar-tract-atlas (licence not "
          "stated in the repository: downloaded on first use, not redistributed).\n")


# ----------------------------------------------------------------------------- data
def model_dir(directory=None) -> Path:
    """~/.dmriplat/models/cerebellum (or $DMRIPLAT_MODELS/cerebellum); 0.19.0 used
    models/synb0/cerebellum, which is still read when present."""
    import os
    if directory:
        return Path(directory)
    root = Path(os.environ.get("DMRIPLAT_MODELS", Path.home() / ".dmriplat" / "models"))
    old = root / "synb0" / "cerebellum"
    return old if (old / "atlases").exists() and not (root / "cerebellum" / "atlases").exists() else root / "cerebellum"


def _get(url, dest: Path, log=print):
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    log(f"  downloading {dest.name}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(dest)
    return dest


def install(atlases=DEFAULT_ATLASES, tracts: bool = True, directory=None, log=print) -> Path:
    d = model_dir(directory)
    files = [f"{_TPL}_T1w.nii", f"{_TPL}_desc-cereb_mask.nii", f"{_TPL}_from-MNI152NLin6AsymC_mode-image_xfm.nii"]
    for a in atlases:
        f, _, lut, _, _ = ATLASES[a]
        files += [f, lut]
    for f in files:
        _get(f"{_DL}/{f}", d / "atlases" / f, log)
    if tracts:
        _get(f"{_TR}/radios_cblo.txt", d / "tracts" / "radios_cblo.txt", log)
        for b in BUNDLE_FILES:
            _get(f"{_TR}/Atlas_bundles_MNI_21p/{b}_all30_MNI_21p.bundlesdata",
                 d / "tracts" / f"{b}_all30_MNI_21p.bundlesdata", log)
    (d / "NOTICE.txt").write_text(NOTICE, encoding="utf-8")
    return d


def installed(directory=None, tracts: bool = True) -> bool:
    d = model_dir(directory)
    ok = (d / "atlases" / f"{_TPL}_T1w.nii").exists()
    return ok and (not tracts or (d / "tracts" / "radios_cblo.txt").exists())


def read_bundlesdata(path) -> np.ndarray:
    """Connectomist .bundlesdata (binary, little endian): per curve an int32 point count and
    the points as float32 triplets. Returns (curves, points, 3) for constant-length curves."""
    raw = np.fromfile(str(path), dtype="<i4")
    n = int(raw[0])
    rec = 1 + 3 * n
    m = len(raw) // rec
    a = raw[: m * rec].reshape(m, rec)
    if not (a[:, 0] == n).all():
        raise ValueError(f"{path}: curves of different lengths")
    return a[:, 1:].view("<f4").reshape(m, n, 3)


def aims_to_mni(p: np.ndarray) -> np.ndarray:
    """The atlas fibres are in millimetres of the FSL MNI152 1 mm grid (182 × 218 × 182) in
    AIMS orientation (x right → left, y anterior → posterior, z superior → inferior); MNI world
    = (90 − x, 91 − y, 109 − z). Checked: 99.6 % of the atlas points fall inside the template
    brain and 90 % in its white matter; the SCP decussation lands at (0, −20, −11)."""
    p = np.asarray(p, np.float64)
    return np.stack([90 - p[..., 0], 91 - p[..., 1], 109 - p[..., 2]], -1)


def tract_atlas(directory=None, max_fibres: int = 3000, seed: int = 0) -> dict:
    """name → (fibres (n, 21, 3) MNI mm, threshold mm)."""
    d = model_dir(directory) / "tracts"
    thr = {}
    for line in (d / "radios_cblo.txt").read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 2:
            thr[parts[0].replace("_all30_MNI_21p", "")] = float(parts[1])
    rng = np.random.default_rng(seed)
    out = {}
    for b in BUNDLE_FILES:
        f = d / f"{b}_all30_MNI_21p.bundlesdata"
        if not f.exists() or b not in thr:
            continue
        fib = read_bundlesdata(f)
        if len(fib) > max_fibres:
            fib = fib[np.sort(rng.choice(len(fib), max_fibres, replace=False))]
        out[b] = (aims_to_mni(fib).astype(np.float32), thr[b])
    return out


def _labels_table(atlas: str, directory=None) -> dict:
    f = model_dir(directory) / "atlases" / ATLASES[atlas][2]
    names = {}
    for line in f.read_text(encoding="utf-8").splitlines():
        p = line.split()
        if not p or not p[0].isdigit():
            continue
        if f.suffix == ".tsv":
            names[int(p[0])] = p[1]
        elif int(p[0]) > 0:
            names[int(p[0])] = p[-1]
    if atlas == "buckner7":
        names = {k: YEO7[k - 1] for k in names}
    elif atlas == "buckner17":
        names = {k: f"Network{k}" for k in names}
    elif atlas == "mdtb10":
        names = {k: MDTB10[k - 1].replace(" ", "_") for k in names}
    return names


def atlas_on_template(atlas: str, directory=None):
    """Atlas labels on the cerebellar MNI152NLin2009cSym template grid (atlases distributed only
    in FSL MNI152NLin6Asym space are brought over with the collection's own deformation)."""
    d = model_dir(directory) / "atlases"
    tpl = nib.load(str(d / f"{_TPL}_T1w.nii"))
    f, space, *_ = ATLASES[atlas]
    img = nib.load(str(d / f))
    lab = np.asarray(img.dataobj).astype(np.int32)
    if space == "MNI":
        xfm = np.asarray(nib.load(str(d / f"{_TPL}_from-MNI152NLin6AsymC_mode-image_xfm.nii")).dataobj,
                         np.float64).reshape(tpl.shape + (3,))
        inv = np.linalg.inv(img.affine)
        v = xfm @ inv[:3, :3].T + inv[:3, 3]
        lab = ndimage.map_coordinates(lab, np.moveaxis(v, -1, 0), order=0, mode="constant", cval=0).astype(np.int32)
    elif lab.shape != tpl.shape:
        raise ValueError(f"{atlas}: unexpected grid {lab.shape}")
    return lab, tpl.affine


# ----------------------------------------------------------------------------- registration
def template_cerebellum(full: np.ndarray, directory=None) -> np.ndarray:
    """The cerebellum alone on the template: the template's own mask also holds the brain stem and
    diencephalon, so the lobular atlas (closed and filled) says which part is cerebellum."""
    lab = np.pad(atlas_on_template("lobules", directory)[0] > 0, 6)
    return ndimage.binary_fill_holes(ndimage.binary_closing(lab, iterations=4))[6:-6, 6:-6, 6:-6] & full


def register_cerebellum(t1: np.ndarray, affine: np.ndarray, seg: np.ndarray, directory=None, start=None, log=print):
    """SUIT-style: the subject's cerebellum and brain stem alone, registered to the cerebellar
    template from the whole-brain affine ``start`` (template → subject; None: centres of mass).
    Returns the warp (template world → subject world) and its quality.

    Both images are cut to the same structures (cerebellum, brain stem, ventral diencephalon,
    fourth ventricle). On ds001226 CON01 the cerebellum then overlaps the template by 0.93 (Dice),
    against 0.91 with the whole-brain warp and 0.86 when the cuts differ."""
    from .autotrack import subject_to_template
    d = model_dir(directory) / "atlases"
    timg = nib.load(str(d / f"{_TPL}_T1w.nii"))
    full = np.asarray(nib.load(str(d / f"{_TPL}_desc-cereb_mask.nii")).dataobj) > 0.5
    tmask = template_cerebellum(full, directory)
    tpl = np.asarray(timg.dataobj, np.float32) * full
    cb = np.isin(seg, CEREBELLUM_CLASSES)
    if cb.sum() < 1000:
        raise ValueError("no cerebellum found in the T1 segmentation (the field of view may exclude it)")
    vs = np.sqrt((affine[:3, :3] ** 2).sum(0))
    region = cb | np.isin(seg, [tp.IDX[n] for n in ("Brain-Stem", "Left-VentralDC", "Right-VentralDC", "4th-Ventricle")])
    sl = ndimage.find_objects(region.astype(np.int8))[0]
    sl = tuple(slice(max(0, s.start - 8), min(n, s.stop + 8)) for s, n in zip(sl, t1.shape))
    crop = (np.asarray(t1, np.float32) * region)[sl]
    caff = affine.copy()
    caff[:3, 3] = affine[:3, :3] @ np.array([s.start for s in sl]) + affine[:3, 3]
    t0 = time.time()
    log("  cerebellum-only registration to the cerebellar template (SUIT-style)")
    warp, q = subject_to_template(crop, caff, tpl, timg.affine, spacing=1.0, log=log, init=start)
    q["seconds"] = round(time.time() - t0, 1)
    # quality in the cerebellum alone
    on_t = warp.sample(crop, caff, tmask.shape, timg.affine)
    cb_t = warp.sample(cb[sl].astype(np.float32), caff, tmask.shape, timg.affine) > 0.5
    both = tmask & cb_t
    q["cerebellum_correlation"] = round(float(np.corrcoef(on_t[both], timg.get_fdata()[both])[0, 1]), 3) if both.sum() > 100 else None
    q["cerebellum_dice"] = round(float(2 * both.sum() / max(tmask.sum() + cb_t.sum(), 1)), 3)
    q["template_cerebellum_covered"] = round(float(both.sum() / max(tmask.sum(), 1)), 3)
    q["cerebellum_ml"] = round(float(cb.sum() * np.prod(vs) / 1000), 1)
    return warp, q


# ----------------------------------------------------------------------------- parcellation
def _fill(lab: np.ndarray, region: np.ndarray, good: np.ndarray, vs, max_mm: float = 8.0) -> np.ndarray:
    """Labels in ``region``: kept where ``good``, else the nearest good label (≤ max_mm)."""
    out = np.where(good, lab, 0)
    if not good.any() or not region.any():
        return out
    sl = ndimage.find_objects(region.astype(np.int8))[0]
    g = good[sl]
    dist, ind = ndimage.distance_transform_edt(~g, sampling=vs, return_indices=True)
    r = region[sl] & ~g & (dist <= max_mm)
    blk = out[sl]
    blk[r] = lab[sl][tuple(ind[:, r])]
    return out


def parcellate(atlas: str, warp, seg: np.ndarray, affine: np.ndarray, directory=None):
    """One cerebellar atlas on the subject's T1 grid; returns (labels, nodes)."""
    from .t1seg import _pull
    lab_t, taff = atlas_on_template(atlas, directory)
    names = _labels_table(atlas, directory)
    vs = np.sqrt((affine[:3, :3] ** 2).sum(0))
    cb = np.isin(seg, CEREBELLUM_CLASSES)
    where = ndimage.binary_dilation(cb, iterations=2)
    pulled = _pull(lab_t, taff, warp, seg.shape, affine, order=0, where=where).astype(np.int32)
    cortex_l, cortex_r = seg == CORTEX_L, seg == CORTEX_R
    wm = np.isin(seg, [WM_L, WM_R])
    nuclei = {k for k, n in names.items() if any(x in n for x in ("Dentate", "Interposed", "Fastigial"))}
    import re

    def _side(n):
        if n.startswith("Left"):
            return "L"
        if n.startswith("Right"):
            return "R"
        m = re.match(r"^[MADS]\d([LR])", n)                     # Nettekoven: M1L, D2Ra …
        return m.group(1) if m else ""
    side = {k: _side(n) for k, n in names.items()}
    lut_side = np.array([""] + [side.get(k, "") for k in range(1, max(names) + 1)], dtype=object)
    lut_nuc = np.zeros(max(names) + 1, bool)
    lut_nuc[list(nuclei)] = True
    P = np.clip(pulled, 0, max(names))
    s_of = lut_side[P]
    is_nuc = lut_nuc[P] & (P > 0)
    final = np.zeros(seg.shape, np.int32)
    for cortex, hemi in ((cortex_l, "L"), (cortex_r, "R")):
        good = cortex & (P > 0) & ~is_nuc & ((s_of == "") | (s_of == hemi))
        final += _fill(P, cortex, good, vs)
    if nuclei:
        final[wm & is_nuc] = P[wm & is_nuc]
    bilateral = atlas in ("mdtb10", "buckner7", "buckner17")          # networks spanning both sides
    if bilateral:
        side = {k: "" for k in names}
        lut_side[:] = ""
        s_of = lut_side[P]
    nodes, out = [], np.zeros_like(final)
    for k in sorted(names):
        if bilateral:
            for hemi, cortex in (("L", cortex_l), ("R", cortex_r)):
                m = (final == k) & cortex
                if m.any():
                    nodes.append({"index": len(nodes) + 1, "name": f"{names[k]}_{hemi}", "structure": "cerebellum",
                                  "hemisphere": hemi, "network": names[k], "atlas": atlas, "source_label": k})
                    out[m] = len(nodes)
        else:
            m = final == k
            if m.any():
                n = names[k]
                net = NETTEKOVEN_DOMAINS.get(n[:1], "") if atlas.startswith("nettekoven") else \
                    ("nuclei" if k in nuclei else "lobule")
                nodes.append({"index": len(nodes) + 1, "name": n, "structure": "cerebellum",
                              "hemisphere": side.get(k) or "M", "network": net, "atlas": atlas, "source_label": k})
                out[m] = len(nodes)
    return out, nodes


# ----------------------------------------------------------------------------- tracts
def resample21(streams, n: int = 21) -> np.ndarray:
    out = np.zeros((len(streams), n, 3), np.float32)
    for i, s in enumerate(streams):
        s = np.asarray(s, float)
        seg = np.linalg.norm(np.diff(s, axis=0), axis=1)
        t = np.concatenate([[0], np.cumsum(seg)])
        u = np.linspace(0, t[-1], n)
        out[i] = np.stack([np.interp(u, t, s[:, c]) for c in range(3)], 1)
    return out


def _length(f: np.ndarray) -> np.ndarray:
    return np.linalg.norm(np.diff(f, axis=-2), axis=-1).sum(-1)


def classify(sub21: np.ndarray, atlas: dict, chunk: int = 4000) -> tuple[np.ndarray, np.ndarray]:
    """Bundle of every streamline (index into ``list(atlas)``, −1: none) and its distance
    d_NE = d_ME + NT to the nearest atlas fibre (Guevara et al. 2012; see the module note)."""
    from scipy.spatial import cKDTree
    names = list(atlas)
    n = len(sub21)
    best = np.full(n, np.inf)
    lab = np.full(n, -1, np.int32)
    ls = _length(sub21)
    mid = sub21[:, sub21.shape[1] // 2]
    for bi, b in enumerate(names):
        fib, thr = atlas[b]
        lc = _length(fib)
        tree = cKDTree(fib[:, fib.shape[1] // 2])
        rev = fib[:, ::-1]
        for s0 in range(0, n, chunk):
            idx = tree.query_ball_point(mid[s0:s0 + chunk], thr)
            rows = np.repeat(np.arange(len(idx)), [len(x) for x in idx])
            if not len(rows):
                continue
            cols = np.concatenate([np.asarray(x, np.int64) for x in idx])
            S = sub21[s0 + rows]
            dA = np.linalg.norm(S - fib[cols], axis=-1).max(1)
            dB = np.linalg.norm(S - rev[cols], axis=-1).max(1)
            l1, l2 = ls[s0 + rows], lc[cols]
            nt = (np.abs(l1 - l2) / np.maximum(np.maximum(l1, l2), 1e-6) + 1) ** 2 - 1
            d = np.minimum(dA, dB) + nt
            ok = d <= thr
            if not ok.any():
                continue
            r, dd = rows[ok] + s0, d[ok]
            m = np.full(n, np.inf)
            np.minimum.at(m, r, dd)
            upd = m < best
            best[upd] = m[upd]
            lab[upd] = bi
    return lab, best


def _group(b: str) -> str:
    stem = b.split("_")[0]
    return next((g for g, members in PATHWAYS.items() if stem in members), "other")


# ----------------------------------------------------------------------------- connectome
def combined_labels(cereb_lab, cereb_nodes, cerebral_lab, cerebral_nodes):
    """Cerebral atlas (its own cerebellar nodes removed) + a cerebellar atlas, one label image."""
    keep = [nd for nd in cerebral_nodes if nd.get("structure") != "cerebellum"]
    remap = np.zeros(len(cerebral_nodes) + 1, np.int32)
    nodes = []
    for nd in keep:
        nodes.append(dict(nd, index=len(nodes) + 1))
        remap[nd["index"]] = len(nodes)
    lab = remap[np.clip(cerebral_lab, 0, len(cerebral_nodes))]
    off = len(nodes)
    for nd in cereb_nodes:
        nodes.append(dict(nd, index=off + nd["index"]))
    lab = np.where(cereb_lab > 0, cereb_lab + off, lab)
    return lab.astype(np.int32), nodes, off


def network_check(C: np.ndarray, nodes: list, n_cerebral: int) -> dict | None:
    """Buckner-7 cerebellar networks × Yeo-7 cerebral networks (Schaefer 7-network names),
    contralateral and ipsilateral: the share of each cerebellar network's streamlines that
    reach the cerebral network of the same name, against what the marginals give by chance."""
    cb = [(i, nd) for i, nd in enumerate(nodes) if i >= n_cerebral and nd.get("atlas") == "buckner7"]
    cx = []
    for i, nd in enumerate(nodes[:n_cerebral]):
        parts = str(nd.get("name", "")).split("_")
        if len(parts) > 2 and parts[0].startswith("7Networks") and parts[2] in _YEO7_SCHAEFER:
            cx.append((i, _YEO7_SCHAEFER.index(parts[2]), "L" if parts[1] == "LH" else "R"))
    if not cb or not cx:
        return None
    res = {}
    for mode in ("contralateral", "ipsilateral"):
        M = np.zeros((7, 7))
        for i, nd in cb:
            a = YEO7.index(nd["network"])
            for j, b, h in cx:
                if (h != nd["hemisphere"]) == (mode == "contralateral"):
                    M[a, b] += C[i, j]
        tot = M.sum()
        if tot <= 0:
            res[mode] = {"matrix": M.tolist(), "streamlines": 0.0}
            continue
        diag = float(np.trace(M) / tot)
        chance = float((M.sum(1) * M.sum(0)).sum() / tot ** 2)
        res[mode] = {"matrix": np.round(M, 3).tolist(), "streamlines": round(float(tot), 2),
                     "same_network_share": round(diag, 4), "chance_share": round(chance, 4),
                     "ratio_to_chance": round(diag / chance, 3) if chance > 0 else None}
    res["networks"] = YEO7
    return res


# ----------------------------------------------------------------------------- workflow
def run_cerebellum(out_dir, t1_dir, *, fod_path=None, gm_path=None, csf_path=None, mask_path=None, maps=None,
                   peaks_path=None, atlases=DEFAULT_ATLASES, cerebral_atlas: str | None = None, n_tracts: int = 100000,
                   directory=None, seed: int = 0, workers=None, log=print) -> dict:
    """``t1_dir``: the T1 route's output (CONNECTOME/T1: T1w_n4, T1w_5tt, BrainChop segmentation,
    T1 → DWI transform, template warp, cerebral parcellations)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    td = Path(t1_dir)
    t0 = time.time()
    if not installed(directory, tracts=fod_path is not None):
        install(atlases, tracts=fod_path is not None, directory=directory, log=log)
    t1img = nib.load(str(td / "T1w_n4.nii.gz"))
    A = t1img.affine
    t1 = np.asarray(t1img.dataobj, np.float32)
    segf = td / "T1w_brainchop_mindsnap.nii.gz"
    seg = tp.segment(td / "T1w_n4.nii.gz", segf, log=log) if not segf.exists() else \
        np.asarray(nib.load(str(segf)).dataobj).astype(np.int16)
    T = np.loadtxt(td / "T1w_to_dwi_world.txt")
    A_dwi = T @ A
    rep = {"atlases": {}, "notice": NOTICE}
    vs = np.sqrt((A[:3, :3] ** 2).sum(0))
    vox_ml = float(np.prod(vs)) / 1000

    log("── cerebellum: registration")
    whole = td / "T1w_template_warp.npz"
    start = None
    if whole.exists():
        from .t1seg import load_warp
        start = load_warp(whole).affine_T
    cwarp, q = register_cerebellum(t1, A, seg, directory, start=start, log=log)
    rep["registration"] = q
    log(f"  cerebellum {q['cerebellum_ml']} ml; on the template: overlap (Dice) {q['cerebellum_dice']}, intensity "
        f"correlation {q['cerebellum_correlation']}; {100 * q['template_cerebellum_covered']:.0f}% of the template "
        f"cerebellum covered by the acquisition")
    if q["template_cerebellum_covered"] < 0.85:
        log("  [NOTE] part of the cerebellum is outside the T1/DWI field of view: parcels there are missing")

    log("── cerebellum: parcellations")
    parc = {}
    for a in atlases:
        lab, nodes = parcellate(a, cwarp, seg, A, directory)
        parc[a] = (lab, nodes)
        nib.save(nib.Nifti1Image(lab.astype(np.int16), A), str(out / f"T1w_cerebellum-{a}.nii.gz"))
        nib.save(nib.Nifti1Image(lab.astype(np.int16), A_dwi), str(out / f"T1w_cerebellum-{a}_space-dwi.nii.gz"))
        ml = np.bincount(lab.ravel(), minlength=len(nodes) + 1)[1:] * vox_ml
        (out / f"cerebellum-{a}_nodes.tsv").write_text(
            "index\tname\themisphere\tnetwork\tvolume_ml\n" + "\n".join(
                f"{nd['index']}\t{nd['name']}\t{nd['hemisphere']}\t{nd['network']}\t{v:.3f}"
                for nd, v in zip(nodes, ml)) + "\n", encoding="utf-8")
        rep["atlases"][a] = {"kind": ATLASES[a][3], "description": ATLASES[a][4], "nodes": len(nodes),
                             "volume_ml": round(float((lab > 0).sum() * vox_ml), 1)}
        log(f"  {a}: {len(nodes)} parcels, {rep['atlases'][a]['volume_ml']} ml ({ATLASES[a][4]})")

    if fod_path is not None:
        rep.update(_tracts(out, td, A, A_dwi, seg, parc, fod_path, gm_path, csf_path, mask_path, maps, cerebral_atlas,
                           n_tracts, directory, seed, log, peaks_path=peaks_path, workers=workers))
    rep["minutes"] = round((time.time() - t0) / 60, 1)
    (out / "cerebellum.json").write_text(json.dumps(rep, indent=2, default=str) + "\n", encoding="utf-8")
    try:
        figures(out, t1, A, seg, parc, rep)
    except Exception as exc:          # figures are a convenience
        log(f"  (figures skipped: {exc})")
    return rep


CORTICOPONTINE = {"FPC": "frontal", "PPC": "parietal", "OPC": "occipital"}


def reassign_by_cortex(results, seg: np.ndarray, seg_affine: np.ndarray, shape, affine, search_mm: float = 4.0):
    """The fronto-, parieto- and occipito-ponto-cerebellar tracts share their route (MCP, pons,
    cerebral peduncle) and differ only in their cortical target, which is how the atlas defines
    them. Shape competition separates them poorly (ds001226 CON01: PPC_R 18,851 streamlines,
    three times its target, PPC_L 0). All streamlines recognised as any of the six are pooled and
    re-assigned by the lobe and hemisphere of their cortical end (the subject's own
    Desikan-Killiany regions from BrainChop, nearest labelled voxel within ``search_mm``); the
    side in the bundle name is that of the cortical end. Streamlines ending in other cortex
    (temporal, cingulate, insula) or none are dropped. Returns (results, summary)."""
    from types import SimpleNamespace
    names = {r.name for r in results}
    fam = [r for r in results if r.name.split("_")[0] in CORTICOPONTINE]
    if not fam:
        return results, None
    pool = [s for r in fam for s in r.streamlines]
    lobe_lut = np.zeros(len(tp.MINDSNAP_LABELS), np.int8)        # 0 none, 1 frontal, 2 parietal, 3 occipital
    side_lut = np.zeros(len(tp.MINDSNAP_LABELS), np.int8)        # 1 left, 2 right
    order = {"frontal": 1, "parietal": 2, "occipital": 3}
    for c in tp.CORTICAL:
        n = tp.MINDSNAP_LABELS[c]
        lobe_lut[c] = order.get(tp._LOBE.get(n[7:], ""), 0)
        side_lut[c] = 1 if n.startswith("ctx-lh") else 2
    cort = np.isin(seg, tp.CORTICAL)
    vs = np.sqrt((seg_affine[:3, :3] ** 2).sum(0))
    dist, ind = ndimage.distance_transform_edt(~cort, sampling=vs, return_indices=True)
    inv = np.linalg.inv(seg_affine)
    out = {f"{k}_{s}": [] for k in CORTICOPONTINE for s in ("L", "R")}
    dropped = 0
    rev = {1: "FPC", 2: "PPC", 3: "OPC"}
    for s in pool:
        s = np.asarray(s, float)
        best = None
        for end in (s[0], s[-1]):
            v = np.rint(end @ inv[:3, :3].T + inv[:3, 3]).astype(int)
            if not ((v >= 0) & (v < seg.shape)).all() or dist[tuple(v)] > search_mm:
                continue
            q = tuple(ind[:, v[0], v[1], v[2]])
            c = seg[q]
            if lobe_lut[c]:
                best = (lobe_lut[c], side_lut[c])
        if best is None:
            dropped += 1
            continue
        out[f"{rev[best[0]]}_{'L' if best[1] == 1 else 'R'}"].append(s)
    keep = [r for r in results if r.name.split("_")[0] not in CORTICOPONTINE]
    for k, streams in out.items():
        if k not in names:
            continue
        old = next(r for r in fam if r.name == k)
        st = dict(old.stats, streamlines=len(streams), reassigned_by_cortex=True)
        if streams:
            L = np.array([np.linalg.norm(np.diff(x, axis=0), axis=1).sum() for x in streams])
            from .autotrack import voxels_of
            st["mean_length_mm"] = round(float(L.mean()), 1)
            st["volume_ml"] = round(float(voxels_of(streams, affine, shape).sum() * abs(np.linalg.det(affine[:3, :3])) / 1000), 2)
        else:
            st["mean_length_mm"], st["volume_ml"] = None, 0.0
        keep.append(SimpleNamespace(name=k, streamlines=streams, tolerance=old.tolerance, stats=st))
    order_names = [r.name for r in results]
    keep.sort(key=lambda r: order_names.index(r.name))
    return keep, {"pooled": len(pool), "dropped": dropped, "counts": {k: len(v) for k, v in out.items()}}


def _share() -> dict:
    """Bundles that run along the same route and do not compete for streamlines: the
    dentato-rubro-thalamo-cortical and the cerebello-thalamo-cortical tract of a side share the
    SCP, red-nucleus and thalamic route (ds001226 CON01: with competition, DRTC_L/R and CTC_R
    ended with 0 streamlines while CTC_L kept them)."""
    out = {}
    for s in ("L", "R"):
        out[f"DRTC_{s}"] = {f"CTC_{s}"}
        out[f"CTC_{s}"] = {f"DRTC_{s}"}
    return out


def CEREBELLAR_AUTOTRACK(seed: int = 0):
    """AutoTrack settings for the cerebellar atlas: a lower stopping threshold than for cerebral
    bundles (peak amplitudes are low in the brain stem, where the long cerebellar routes cross:
    ds001226 CON01, CTC_R with 0.6 × Otsu: 5 % of tracked streamlines within 30 mm, 0.3 ×: 8 %;
    median length 95 → 102 mm of the atlas's 145), more batches before a low yield ends a bundle,
    and shared streamlines for the overlapping thalamo-cortical routes. On CON01 this took
    FPC_L 0 → 6,144, OPC_R 0 → 1,943, CPH_R 0 → 2,400 and PPC_L 80 → 1,053 streamlines."""
    from .autotrack import AutoTrackParams
    return AutoTrackParams(max_seconds=180.0, seed=seed, otsu_range=(0.25, 0.45), min_batches=25,
                           share=_share())


class _TractAtlas:
    """The cerebellar tract atlas in the interface AutoTrack expects (names, select, tract)."""

    def __init__(self, atlas: dict):
        self.names = list(atlas)
        self._f = [atlas[n][0] for n in self.names]

    def select(self, query=None) -> list:
        return list(range(len(self.names)))

    def tract(self, t) -> list:
        return [np.asarray(f, np.float64) for f in self._f[t]]


class _ToDWI:
    """Template → T1 warp followed by the rigid T1 → DWI transform."""

    def __init__(self, warp, T):
        self.warp, self.T = warp, T

    def map_points(self, p):
        q = self.warp.map_points(p)
        return q @ self.T[:3, :3].T + self.T[:3, 3]


def _tracts(out, td, A, A_dwi, seg, parc, fod_path, gm_path, csf_path, mask_path, maps, cerebral_atlas, n_tracts,
            directory, seed, log, peaks_path=None, workers=None) -> dict:
    from .act import ProbParams, mtnormalise, track_probabilistic
    from .connectome import build
    from .t1seg import load_warp
    from .tracking import load_streamlines, save_streamlines
    rep = {}
    fimg = nib.load(str(fod_path))
    aff = fimg.affine
    mask = np.asarray(nib.load(str(mask_path)).dataobj) > 0
    # how much of the brain stem and cerebellum the diffusion brain mask covers: nothing is
    # tracked outside it (ds001226 sub-CON01 with the plain Otsu mask: 18% of the brain stem)
    cov = {}
    minv = np.linalg.inv(aff) @ A_dwi
    for nm, labels in (("brain_stem", [tp.IDX["Brain-Stem"]]), ("cerebellum", CEREBELLUM_CLASSES)):
        ii = np.argwhere(np.isin(seg, labels))
        if len(ii):
            v = np.rint(ii @ minv[:3, :3].T + minv[:3, 3]).astype(int)
            ok = ((v >= 0) & (v < mask.shape)).all(1)
            cov[nm] = round(float(mask[tuple(v[ok].T)].sum() / len(v)), 3)
    rep["mask_coverage"] = cov
    low = {k: c for k, c in cov.items() if c < 0.8}
    if low:
        log("  [WARNING] the diffusion brain mask leaves out part of the " + ", ".join(
            f"{k.replace('_', ' ')} ({100 * (1 - c):.0f}%)" for k, c in low.items())
            + ": streamlines cannot reach it, so cerebello-cerebral connections will be missing")
    else:
        log("  diffusion brain mask covers " + ", ".join(f"{100 * c:.0f}% of the {k.replace('_', ' ')}" for k, c in cov.items()))
    T = np.loadtxt(td / "T1w_to_dwi_world.txt")
    warp = _ToDWI(load_warp(td / "T1w_template_warp.npz"), T)
    atlas = tract_atlas(directory)
    names = list(atlas)
    pmaps = {}
    for k, v in (maps or {}).items():
        im = nib.load(str(v))
        a_ = np.asarray(im.dataobj, np.float32)
        pmaps[k] = (a_[..., 0] if a_.ndim == 4 else a_, im.affine)

    # 1. the atlas bundles, tracked AutoTrack-style (deterministic peak tracking inside each mapped
    #    atlas bundle, recognised by its distance to the bundle) — as the atlas itself was built,
    #    from deterministic tracking — rather than picked out of a whole-brain tractogram
    rows, prof_rows = {}, []
    if peaks_path is not None and Path(peaks_path).exists():
        from .autotrack import autotrack
        from .tractometry import profile
        log(f"── cerebellum: {len(names)} cerebellar tracts (multi-subject atlas, AutoTrack-style tracking)")
        pk = nib.load(str(peaks_path))
        vec = np.asarray(pk.dataobj, np.float32)
        vec = vec.reshape(vec.shape[:3] + (-1, 3))
        metric = np.linalg.norm(np.nan_to_num(vec), axis=-1)
        loaded = {k: v[0] for k, v in pmaps.items() if v[0].shape == mask.shape}
        bdir = out / "bundles"
        bdir.mkdir(exist_ok=True)
        res = autotrack(vec, metric, mask, pk.affine, _TractAtlas(atlas), warp, None, CEREBELLAR_AUTOTRACK(seed),
                        loaded, log, workers=workers)
        res, reassigned = reassign_by_cortex(res, seg, A_dwi, mask.shape, aff)
        if reassigned:
            rep["corticopontine_reassignment"] = reassigned
            log("  cortico-ponto-cerebellar tracts by cortical endpoint (frontal / parietal / occipital lobe of "
                "the subject's own parcellation): " + ", ".join(f"{k} {v}" for k, v in reassigned["counts"].items())
                + f"; {reassigned['dropped']} pooled streamlines ended elsewhere")
        for r in res:
            b = r.name
            stem = b.split("_")[0]
            st = r.stats
            row = {"bundle": b, "name": BUNDLES.get(stem, stem) + (f" ({b.split('_')[1]})" if "_" in b else ""),
                   "pathway": _group(b), "streamlines": int(st.get("streamlines", 0)),
                   "target": st.get("target"), "tolerance_mm": st.get("tolerance_mm"),
                   "mean_length_mm": st.get("mean_length_mm"), "volume_ml": st.get("volume_ml")}
            for k in loaded:
                if f"mean_{k}" in st:
                    row[f"mean_{k}"] = round(float(st[f"mean_{k}"]), 5)
            if r.streamlines:
                save_streamlines(r.streamlines, bdir / f"{b}.tck")
                if pmaps and len(r.streamlines) >= 10:
                    pr = profile([np.asarray(x, float) for x in r.streamlines], pmaps)
                    for k, vals in pr["values"].items():
                        for j, v in enumerate(vals):
                            prof_rows.append((b, j, k, v, int(pr["streamlines_per_node"][j])))
            rows[b] = row
        def _other(b):
            return b[:-1] + ("R" if b.endswith("L") else "L") if b.endswith(("_L", "_R")) else None
        weak = {b: r for b, r in rows.items() if r["streamlines"] < 20
                or (_other(b) in rows and r["streamlines"] < 0.2 * rows[_other(b)]["streamlines"])}
        for b in weak:
            rows[b]["flag"] = (f"{rows[b]['streamlines']} streamlines" + (f" vs {rows[_other(b)]['streamlines']} in "
                               f"{_other(b)}" if _other(b) in rows else ""))
        if weak:
            log(f"  [WARNING] {len(weak)} cerebellar tract(s) to check (under 20 streamlines, or under a fifth of the "
                f"other side): " + ", ".join(f"{b} ({r['flag']})" for b, r in weak.items())
                + " (the atlas authors also found DRTC and CPH hard to segment automatically)")
        cols = ["bundle", "name", "pathway", "flag", "streamlines", "target", "tolerance_mm", "mean_length_mm", "volume_ml"] + \
            sorted({c for r in rows.values() for c in r if c.startswith("mean_") and c != "mean_length_mm"})
        (out / "cerebellar_bundles.tsv").write_text("\t".join(cols) + "\n" + "\n".join(
            "\t".join(str(r.get(c, "")) for c in cols) for r in rows.values()) + "\n", encoding="utf-8")
        with open(out / "cerebellar_profiles.tsv", "w", encoding="utf-8") as f:
            f.write("bundle\tnode\tmetric\tvalue\tstreamlines\tok\n")
            for b, j, k, v, n in prof_rows:
                f.write(f"{b}\t{j}\t{k}\t{'' if not np.isfinite(v) else f'{v:.6g}'}\t{n}\t{int(n >= 5 and np.isfinite(v))}\n")
        rep["bundles"] = rows
    else:
        log("  [NOTE] no peaks: cerebellar tracts skipped")

    # 2. probabilistic ACT tractogram from the cerebellar white matter and brain stem → connectomes
    fod = np.asarray(fimg.dataobj, np.float32)
    csf = np.asarray(nib.load(str(csf_path)).dataobj, np.float32)
    csf = csf[..., 0] if csf.ndim == 4 else csf
    gm = np.zeros_like(csf)
    if gm_path is not None and Path(gm_path).exists():
        gm = np.asarray(nib.load(str(gm_path)).dataobj, np.float32)
        gm = gm[..., 0] if gm.ndim == 4 else gm
    fodn, *_ = mtnormalise(fod, gm, csf, mask)
    del fod
    five = np.asarray(nib.load(str(td / "T1w_5tt.nii.gz")).dataobj, np.float32)
    seeds = np.isin(seg, SEED_CLASSES)
    tck = out / f"cerebellar_tractogram_{n_tracts}.tck"
    log(f"── cerebellum: probabilistic ACT tracking from the cerebellar white matter and brain stem ({n_tracts})")
    t = time.time()
    if tck.exists():
        sl = [np.asarray(s, np.float32) for s in load_streamlines(tck)]
        log(f"  reusing {tck.name}")
    else:
        sl, _ = track_probabilistic(fodn, five[..., :4], mask, aff, seeds, ProbParams(n_tracts=n_tracts, seed=seed),
                                    log=log, tissue_affine=A_dwi)
        save_streamlines(sl, tck)
    rep["tracking"] = {"streamlines": len(sl), "seconds": round(time.time() - t, 1),
                       "seeds": "cerebellar white matter, brain stem, ventral diencephalon (BrainChop)"}

    # pathway of each streamline: the peduncle it runs through (atlas peduncles mapped to the subject)
    inv = np.linalg.inv(aff)
    ped = {}
    for g, keys in (("efferent_SCP", ["SCP"]), ("afferent_MCP", ["MCP"]), ("spinal_ICP", ["ICP_L", "ICP_R"])):
        m = np.zeros(mask.shape, bool)
        for k in keys:
            if k in atlas:
                pts = warp.map_points(atlas[k][0][:, 4:17].reshape(-1, 3))     # the peduncle core, not the ends
                v = np.rint(pts @ inv[:3, :3].T + inv[:3, 3]).astype(int)
                ok = ((v >= 0) & (v < mask.shape)).all(1)
                m[tuple(v[ok].T)] = True
        ped[g] = ndimage.binary_dilation(m) & mask
    group = np.full(len(sl), "", object)
    for i, s in enumerate(sl):
        v = np.clip(np.rint(s @ inv[:3, :3].T + inv[:3, 3]).astype(int), 0, np.array(mask.shape) - 1)
        for g, m in ped.items():
            if m[tuple(v.T)].sum() >= 3:
                group[i] = g
                break
    rep["tractogram_pathways"] = {g: int((group == g).sum()) for g in ped} | {"none": int((group == "").sum())}
    log("  streamlines by peduncle: " + ", ".join(f"{g} {n}" for g, n in rep["tractogram_pathways"].items()))

    cer = _cerebral_atlas(td, cerebral_atlas)
    if cer is None:
        log("  [NOTE] no cerebral parcellation in the T1 folder: cerebello-cerebral connectomes skipped")
        return rep
    cname, clab, cnodes = cer
    rep["connectomes"] = {}
    for a, (cl, cn) in parc.items():
        lab_all, nodes, ncer = combined_labels(cl, cn, clab, cnodes)
        d = out / f"connectome_{a}+{cname}"
        d.mkdir(exist_ok=True)
        (d / "nodes.tsv").write_text("index\tname\tstructure\themisphere\tnetwork\n" + "\n".join(
            f"{nd['index']}\t{nd['name']}\t{nd.get('structure', '')}\t{nd.get('hemisphere', '')}\t{nd.get('network', '')}"
            for nd in nodes) + "\n", encoding="utf-8")
        info = {"cerebral_atlas": cname, "cerebral_nodes": ncer, "cerebellar_nodes": len(cn)}
        C = build(sl, lab_all, A_dwi, nodes)
        np.savetxt(d / "connectome_count.txt", C.count, fmt="%.6g")
        info["all"] = {"streamlines": len(sl), "both_ends_assigned": round(C.assigned_fraction, 4),
                       "cerebello_cerebral": float(C.count[ncer:, :ncer].sum()),
                       "within_cerebellum": float(np.triu(C.count[ncer:, ncer:]).sum())}
        for g in ped:
            idx = np.flatnonzero(group == g)
            if len(idx) < 5:
                continue
            Cg = build([sl[i] for i in idx], lab_all, A_dwi, nodes)
            np.savetxt(d / f"connectome_count_{g}.txt", Cg.count, fmt="%.6g")
            info[g] = {"streamlines": int(len(idx)), "cerebello_cerebral": float(Cg.count[ncer:, :ncer].sum())}
        nc = network_check(C.count, nodes, ncer)
        if nc:
            info["networks"] = nc
            c = nc.get("contralateral", {})
            if c.get("ratio_to_chance") is not None:
                log(f"  {a} × {cname}: {100 * c['same_network_share']:.0f}% of cerebellar-network streamlines reach the "
                    f"same contralateral Yeo network (chance {100 * c['chance_share']:.0f}%, ratio {c['ratio_to_chance']})")
        (d / "connectome.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        rep["connectomes"][a] = info
    return rep


def _cerebral_atlas(td: Path, name: str | None):
    """A cerebral parcellation made by the T1 route: the one asked for, else a Schaefer
    7-network one (for the network check), else dk-t1, else any."""
    files = sorted(td.glob("T1w_atlas-*.nii.gz"))
    avail = [f.name[len("T1w_atlas-"):-len(".nii.gz")] for f in files if "_space-" not in f.name]
    if not avail:
        return None
    if name not in avail:
        name = next((a for a in avail if a.startswith("schaefer") and a.endswith("-7")), None) or \
            ("dk-t1" if "dk-t1" in avail else avail[0])
    lab = np.asarray(nib.load(str(td / f"T1w_atlas-{name}.nii.gz")).dataobj).astype(np.int32)
    if name == "dk-t1":
        nodes = tp.nodes()
    else:
        from . import parcellation as pc
        nodes = pc.combined_atlas(name, "tian-s1", "suit").nodes
    return name, lab, nodes


# ----------------------------------------------------------------------------- figures
def figures(out: Path, t1, A, seg, parc, rep) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cb = np.isin(seg, CEREBELLUM_CLASSES)
    if not cb.any():
        return
    c = np.round(np.argwhere(cb).mean(0)).astype(int)
    rng = np.random.default_rng(1)
    cmap = matplotlib.colors.ListedColormap(rng.uniform(0.15, 1, (256, 3)))
    names = list(parc)
    fig, ax = plt.subplots(len(names), 3, figsize=(11, 3.4 * len(names)), squeeze=False)
    sl = ndimage.find_objects(ndimage.binary_dilation(cb, iterations=6).astype(np.int8))[0]
    for r, a in enumerate(names):
        lab = parc[a][0]
        for k, axis in enumerate((0, 1, 2)):
            T = np.take(t1, c[axis], axis)
            L = np.take(lab, c[axis], axis).astype(float)
            crop = tuple(s for i, s in enumerate(sl) if i != axis)
            T, L = T[crop], L[crop]
            ax[r, k].imshow(T.T, cmap="gray", origin="lower")
            ax[r, k].imshow(np.ma.masked_where(L.T == 0, L.T % 256), cmap=cmap, vmin=0, vmax=255, alpha=0.55,
                            origin="lower", interpolation="nearest")
            ax[r, k].axis("off")
        ax[r, 0].set_title(f"{a}: {ATLASES[a][4]}", fontsize=8, loc="left")
    fig.suptitle("Cerebellar parcellations on the subject's T1 (cerebellum-only registration)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "cerebellum_parcellations.png", dpi=100)
    plt.close(fig)
    bun = rep.get("bundles") or {}
    if bun:
        fig, ax = plt.subplots(figsize=(10, 3.6))
        bs = list(bun)
        colors = {g: col for g, col in zip(list(PATHWAYS) + ["other"],
                                           ["#d1495b", "#2e86ab", "#66a182", "#edae49", "#888888"])}
        ax.bar(range(len(bs)), [bun[b]["streamlines"] for b in bs], color=[colors[bun[b]["pathway"]] for b in bs])
        ax.set_xticks(range(len(bs)))
        ax.set_xticklabels(bs, rotation=60, fontsize=7)
        ax.set_ylabel("streamlines")
        ax.set_yscale("symlog")
        for g, col in colors.items():
            ax.bar([0], [0], color=col, label=g.replace("_", " "))
        ax.legend(fontsize=7)
        ax.set_title("Cerebellar tracts (multi-subject atlas, Carrasco Guerrero et al. 2026)", fontsize=9)
        fig.tight_layout()
        fig.savefig(out / "cerebellar_bundles.png", dpi=100)
        plt.close(fig)
    for a, info in (rep.get("connectomes") or {}).items():
        nc = info.get("networks")
        if not nc or "contralateral" not in nc:
            continue
        fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
        for k, mode in enumerate(("contralateral", "ipsilateral")):
            M = np.asarray(nc[mode]["matrix"], float)
            Mn = M / np.maximum(M.sum(1, keepdims=True), 1e-12)
            ax[k].imshow(Mn, cmap="magma", vmin=0)
            ax[k].set_xticks(range(7))
            ax[k].set_xticklabels(YEO7, rotation=60, fontsize=7)
            ax[k].set_yticks(range(7))
            ax[k].set_yticklabels(YEO7, fontsize=7)
            ax[k].set_xlabel("cerebral network (Yeo 7)", fontsize=8)
            ax[k].set_ylabel("cerebellar network (Buckner 7)", fontsize=8)
            ax[k].set_title(f"{mode}: same network {100 * nc[mode].get('same_network_share', 0):.0f}% "
                            f"(chance {100 * nc[mode].get('chance_share', 0):.0f}%)", fontsize=8)
        fig.suptitle("Where each cerebellar network's streamlines reach in the cerebrum (row-normalised)", fontsize=9)
        fig.tight_layout()
        fig.savefig(out / f"cerebellum_networks_{a}.png", dpi=100)
        plt.close(fig)


def main(argv=None) -> int:
    import argparse
    p = argparse.ArgumentParser(prog="dmri-cerebellum",
                                description="Cerebellar structural/functional parcellation, tracts and connectomes on "
                                            "a dmriplat result folder (needs the T1 route: --t1 --connectome, or the "
                                            "cerebellum step of dmri-preproc).")
    p.add_argument("results", help="dmriplat output folder of one subject")
    p.add_argument("--atlases", default=",".join(DEFAULT_ATLASES),
                   help="comma list of: " + ", ".join(ATLASES))
    p.add_argument("--cerebral-atlas", help="cerebral parcellation for the connectomes (default: a Schaefer "
                                            "7-network one if present)")
    p.add_argument("--tracts", type=int, default=100000, help="cerebellar streamlines (0: parcellation only)")
    p.add_argument("-o", "--out", help="output folder (default: <results>/CEREBELLUM)")
    a = p.parse_args(argv)
    res = Path(a.results)
    kw = {}
    if a.tracts:
        fod = next(iter(sorted((res / "FOD").glob("*_wmfod.nii.gz"))), None)
        if fod is None:
            raise SystemExit("no FODs in the results (needs --recon csd); use --tracts 0 for parcellation only")
        stem = fod.name[: -len("_wmfod.nii.gz")]
        from .tractometry import find_maps
        kw = dict(fod_path=fod, gm_path=res / "FOD" / f"{stem}_gm.nii.gz", csf_path=res / "FOD" / f"{stem}_csf.nii.gz",
                  peaks_path=res / "FOD" / f"{stem}_peaks.nii.gz",
                  mask_path=res / "FOD" / f"{stem}_mask.nii.gz", maps=find_maps([res / "TENSOR", res / "MICRO"]),
                  n_tracts=a.tracts)
    run_cerebellum(Path(a.out) if a.out else res / "CEREBELLUM", res / "CONNECTOME" / "T1",
                   atlases=[x for x in a.atlases.split(",") if x], cerebral_atlas=a.cerebral_atlas, **kw)
    return 0

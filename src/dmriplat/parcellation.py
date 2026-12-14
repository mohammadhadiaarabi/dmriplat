"""Parcellations for connectomes: download, combine, and map into subject space.

Node sets follow micapipe's layout (Cruces et al., NeuroImage 2022): subcortical nodes
first, then cortical, then cerebellar. Volumetric MNI atlases (no FreeSurfer surfaces):

* cortex: Schaefer et al. 2018 (Cereb Cortex 28:3095), 100–1000 parcels, 7 or 17 networks,
  FSL MNI152 1 mm — MIT licence (ThomasYeoLab/CBIG).
* subcortex: Tian et al. 2020 (Nat Neurosci 23:1421), Melbourne Subcortex Atlas S1–S4 (3T),
  from github.com/yetianmed/subcortex — cite Tian et al. 2020.
* cerebellum: SUIT lobules (Diedrichsen et al. 2009), CC BY-NC 3.0, as distributed in DSI
  Studio's public atlas repository.
* further atlases from the same public repository (github.com/frankyeh/data-atlas), each under
  its own licence (shown by ``dmri-models install atlases`` and written to NOTICE.txt):
  Brainnetome (Fan 2016), HCP-MMP 1.0 (Glasser 2016, volumetric), HCPex (Huang 2022), DKT
  (Klein & Tourville 2012), Julich-Brain 3.1 (Amunts 2020), Brodmann (Pijnenburg 2021),
  CerebrA (Manera 2020); subcortex: DKT subcortical, THOMAS thalamic nuclei (Saranathan
  2021), ATAG basal ganglia (Keuken 2014).

Whole-brain atlases (Brainnetome, HCPex, Julich, CerebrA) carry their own subcortical regions;
the separate subcortex atlas is then not added on top (their cerebellar regions, if any,
take precedence over SUIT, which fills the rest). Nodes are always ordered subcortex → cortex → cerebellum.

Files are downloaded by ``dmri-models install atlases`` into the models folder, not bundled.
Mapping to the subject uses the template → subject warp (affine + demons) by *forward*
mapping with a majority vote per subject voxel (see ``to_subject``).
"""

from __future__ import annotations

import os
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import nibabel as nib
import numpy as np

_CBIG = ("https://raw.githubusercontent.com/ThomasYeoLab/CBIG/master/stable_projects/brain_parcellation/"
         "Schaefer2018_LocalGlobal/Parcellations/MNI")
_TIAN = "https://raw.githubusercontent.com/yetianmed/subcortex/master/Group-Parcellation/3T/Subcortex-Only"
_SUIT = "https://raw.githubusercontent.com/frankyeh/data-atlas/main/human"
# name → (file stem in the DSI Studio atlas repository, kind, citation/licence)
DSI_ATLASES = {
    "brainnetome": ("Brainnectome", "whole", "Fan L et al., Cereb Cortex 2016;26:3508. Non-commercial, share-alike, attribution."),
    "hcp-mmp": ("HCP-MMP", "cortex", "Glasser MF et al., Nature 2016;536:171. WU-Minn HCP open-access data use terms."),
    "hcpex": ("HCPex", "whole", "Huang CC et al., Brain Struct Funct 2022;227:763. GPL-3.0 (github.com/wayalan/HCPex)."),
    "dkt": ("FreeSurferDKT_Cortical", "cortex", "Klein A, Tourville J, Front Neurosci 2012;6:171 (DKT protocol)."),
    "julich": ("JulichBrain", "whole", "Amunts K et al., Science 2020;369:988; Julich-Brain v3.1, CC BY-NC-SA 4.0."),
    "brodmann": ("Brodmann", "cortex", "Pijnenburg R et al., NeuroImage 2021;239:118274. CC BY-NC-SA 4.0."),
    "cerebra": ("CerebrA", "whole", "Manera AL et al., Sci Data 2020;7:237. MNI/McGill permissive licence."),
    "dkt-subcortical": ("FreeSurferDKT_Subcortical", "subcortex", "FreeSurfer aseg labels (Fischl 2002) in MNI space."),
    "thomas": ("THOMAS", "subcortex", "Saranathan M et al., Sci Data 2021;8:275. CC0."),
    "atag": ("ATAG_basal_ganglia", "subcortex", "Keuken MC et al., NeuroImage 2014;94:40 (ATAG)."),
}
CORTICAL = tuple(f"schaefer-{n}-{k}" for k in (7, 17) for n in (100, 200, 300, 400, 500, 600, 700, 800, 900, 1000)) + \
    tuple(k for k, v in DSI_ATLASES.items() if v[1] in ("cortex", "whole"))
SUBCORTICAL = ("tian-s1", "tian-s2", "tian-s3", "tian-s4") + tuple(k for k, v in DSI_ATLASES.items() if v[1] == "subcortex")
CEREBELLAR = ("suit",)

NOTICE = """Atlases downloaded by dmriplat (not redistributed):
- Schaefer 2018 cortical parcellations: MIT licence, Computational Brain Imaging Group (ThomasYeoLab/CBIG).
  Cite Schaefer A et al., Cereb Cortex 2018;28:3095-3114.
- Melbourne Subcortex Atlas: github.com/yetianmed/subcortex. Cite Tian Y et al., Nat Neurosci 2020;23:1421-1432.
- SUIT cerebellar lobules: CC BY-NC 3.0. Cite Diedrichsen J et al., NeuroImage 2009;46:39-46.
""" + "".join(f"- {k} ({v[0]}): {v[2]}\n" for k, v in DSI_ATLASES.items())


def atlas_dir() -> Path:
    return Path(os.environ.get("DMRIPLAT_MODELS", Path.home() / ".dmriplat" / "models")) / "atlases"


def _files(name: str) -> dict:
    if name.startswith("schaefer"):
        _, n, k = name.split("-")  # schaefer-400-7
        stem = f"Schaefer2018_{n}Parcels_{k}Networks_order"
        return {f"{stem}_FSLMNI152_1mm.nii.gz": f"{_CBIG}/{stem}_FSLMNI152_1mm.nii.gz",
                f"{stem}.txt": f"{_CBIG}/freeview_lut/{stem}.txt"}
    if name.startswith("tian"):
        s = name.split("-")[1].upper()  # tian-s1
        return {f"Tian_Subcortex_{s}_3T.nii": f"{_TIAN}/Tian_Subcortex_{s}_3T.nii",
                f"Tian_Subcortex_{s}_3T_label.txt": f"{_TIAN}/Tian_Subcortex_{s}_3T_label.txt"}
    if name in DSI_ATLASES:
        stem = DSI_ATLASES[name][0]
        return {f"{stem}.nii.gz": f"{_SUIT}/{stem}.nii.gz", f"{stem}.txt": f"{_SUIT}/{stem}.txt"}
    if name == "suit":
        return {"Cerebellum-SUIT.nii.gz": f"{_SUIT}/Cerebellum-SUIT.nii.gz", "Cerebellum-SUIT.txt": f"{_SUIT}/Cerebellum-SUIT.txt"}
    raise ValueError(f"unknown atlas {name!r}")


def install(names=("schaefer-100-7", "schaefer-200-7", "schaefer-400-7", "tian-s1", "suit"), directory=None,
            log=print) -> Path:
    d = Path(directory) if directory else atlas_dir()
    d.mkdir(parents=True, exist_ok=True)
    for n in names:
        if n == "dk-t1":            # made from the subject's T1 (t1_parcellation), nothing to download
            continue
        for fname, url in _files(n).items():
            if not (d / fname).exists():
                log(f"downloading {fname}")
                urllib.request.urlretrieve(url, d / fname)
    (d / "NOTICE.txt").write_text(NOTICE, encoding="utf-8")
    return d


@dataclass
class Atlas:
    labels: np.ndarray        # int volume, 0 = background, nodes 1..N in node order
    affine: np.ndarray
    nodes: list               # dicts: index, name, structure, hemisphere, network
    dropped: list = field(default_factory=list)   # regions left out as too small (name, atlas, ml)


def _load_part(name: str, d: Path):
    f = _files(name)
    img_name = [k for k in f if k.endswith((".nii", ".nii.gz"))][0]
    img = nib.load(str(d / img_name))
    lab = np.rint(np.asarray(img.dataobj)).astype(int)
    txt = (d / [k for k in f if k.endswith(".txt")][0]).read_text(encoding="utf-8").splitlines()
    if name.startswith("schaefer"):
        names = {int(ln.split()[0]): ln.split()[1] for ln in txt if ln.strip()}
        meta = {}
        for v, n in names.items():
            parts = n.split("_")
            meta[v] = {"name": n, "structure": "cortex", "hemisphere": "L" if parts[1] == "LH" else "R",
                       "network": parts[2]}
    elif name.startswith("tian"):
        names = [ln.strip() for ln in txt if ln.strip()]
        meta = {i + 1: {"name": n, "structure": "subcortex", "hemisphere": "R" if n.endswith("rh") else "L",
                        "network": "subcortex"} for i, n in enumerate(names)}
    elif name in DSI_ATLASES:
        meta = {}
        for ln in txt:
            f_ = ln.split()
            if len(f_) < 2 or not f_[0].lstrip("-").isdigit() or int(f_[0]) == 0:
                continue
            v, n = int(f_[0]), f_[1]
            st = _structure(name, v, n)
            if st:
                meta[v] = {"name": n, "structure": st, "hemisphere": _hemisphere(n),
                           "network": st if st != "cortex" else name}
    else:
        meta = {}
        for ln in txt:
            if ln.strip():
                v, n = ln.split(maxsplit=1)
                hemi = "L" if n.startswith("Left") else "R" if n.startswith("Right") else "M"
                meta[int(v)] = {"name": n.strip(), "structure": "cerebellum", "hemisphere": hemi, "network": "cerebellum"}
    return lab, img.affine, meta


_DROP = ("vessel", "ventricle", "white_matter", "optic_chiasm", "unknown", "csf", "brainstem", "brain_stem")
_SUBC = ("thalam", "caudate", "putamen", "pallid", "accumbens", "amygdala", "amyg", "hippocamp", "ventral_dc",
         "ventral_diencephalon", "basal_forebrain", "striat", "subthalam", "nigra", "red_nucleus", "geniculate",
         "pulvinar", "zona_incerta", "metathalamus", "bed_nucleus", "tuberculum")
_CBLM = ("cerebell", "vermi", "vermal", "dentate", "fastigial", "interposed")


def _structure(name: str, v: int, n: str):
    """subcortex / cortex / cerebellum for a label of a DSI-repository atlas (None: not a node)."""
    kind = DSI_ATLASES[name][1]
    low = n.lower()
    if any(k in low for k in _DROP):
        return None
    if kind in ("subcortex", "cortex"):
        return kind
    if name == "brainnetome":
        return "subcortex" if v >= 211 else "cortex"
    if name == "hcpex":
        return "subcortex" if v > 360 else "cortex"
    if any(k in low for k in _CBLM):
        return "cerebellum"
    if any(k in low for k in _SUBC):
        return "subcortex"
    return "cortex"


def _hemisphere(n: str) -> str:
    low = n.lower()
    if low.startswith(("l_", "l-", "left")) or low.endswith(("_l", "-l", "_lh", "lh")):
        return "L"
    if low.startswith(("r_", "r-", "right")) or low.endswith(("_r", "-r", "_rh", "rh")):
        return "R"
    return "M"


def kind(name: str) -> str:
    """'cortex', 'whole', 'subcortex' or 'cerebellum'."""
    if name in DSI_ATLASES:
        return DSI_ATLASES[name][1]
    return "cortex" if name.startswith("schaefer") else "subcortex" if name.startswith("tian") else "cerebellum"


def combined_atlas(cortex: str = "schaefer-400-7", subcortex: str | None = "tian-s1", cerebellum: str | None = "suit",
                   directory=None, min_ml: float = 0.1) -> Atlas:
    """One label volume on the cortical atlas's 1 mm MNI grid; nodes ordered subcortex, cortex,
    cerebellum. A whole-brain cortical atlas brings its own subcortical regions (and the
    separate subcortex atlas is then not added); its own cerebellar regions, if any, take
    precedence over the cerebellum atlas, which fills the rest. Regions smaller than ``min_ml``
    in the atlas (SUIT's Vermis_CrusI: 0.03 ml, about 4 voxels at 2 mm) cannot be reached reliably
    by tractography and are left out (listed in ``Atlas.dropped``)."""
    d = Path(directory) if directory else atlas_dir()
    lab_c, aff_c, meta_c = _load_part(cortex, d)
    structs = {m["structure"] for m in meta_c.values()}
    if "subcortex" in structs:
        subcortex = None
    parts = [p for p in (subcortex, cortex, cerebellum) if p]
    ijk = np.indices(lab_c.shape).reshape(3, -1).T
    world = ijk @ aff_c[:3, :3].T + aff_c[:3, 3]
    taken = np.zeros(lab_c.shape, bool)
    regions = []
    for p in parts:
        lab, aff, meta = (lab_c, aff_c, meta_c) if p == cortex else _load_part(p, d)
        if lab.shape != lab_c.shape or not np.allclose(aff, aff_c):
            vox = np.rint((world - aff[:3, 3]) @ np.linalg.inv(aff[:3, :3]).T).astype(int)
            ok = np.all((vox >= 0) & (vox < np.array(lab.shape)), 1)
            res = np.zeros(len(world), int)
            res[ok] = lab[tuple(vox[ok].T)]
            lab = res.reshape(lab_c.shape)
        flat_lab = lab.ravel()
        order_ = np.argsort(flat_lab, kind="stable")             # voxel indices grouped by label
        sorted_lab = flat_lab[order_]
        for v in sorted(meta):
            lo_, hi_ = np.searchsorted(sorted_lab, [v, v + 1])
            idx = order_[lo_:hi_]
            idx = idx[~taken.ravel()[idx]]                     # earlier parts (subcortex) take precedence
            if not len(idx):
                continue
            taken.ravel()[idx] = True
            regions.append((meta[v], p, int(v), idx))          # voxel indices, not a full mask per region
    order = {"subcortex": 0, "cortex": 1, "cerebellum": 2}
    regions.sort(key=lambda r: order.get(r[0]["structure"], 1))   # stable: atlas order within a structure
    out = np.zeros(lab_c.shape, np.int32)
    nodes, dropped = [], []
    vox_ml = abs(float(np.linalg.det(aff_c[:3, :3]))) / 1000
    for m, p, v, sel in regions:
        ml = float(len(sel)) * vox_ml
        if ml < min_ml:
            dropped.append({"name": m["name"], "atlas": p, "ml": round(ml, 3)})
            continue
        nodes.append(dict(m, index=len(nodes) + 1, atlas=p, source_label=v))
        out.ravel()[sel] = len(nodes)
    return Atlas(out, aff_c, nodes, dropped)


def to_subject(atlas: Atlas, warp, subject_shape, subject_affine, mask=None) -> np.ndarray:
    """Forward-map atlas voxels (MNI) to the subject grid by majority vote.

    Every atlas voxel near a labelled one — background included — is sent to subject space;
    a subject voxel is labelled only when most samples landing in it are labelled (then with
    their most frequent label), which is what nearest-neighbour resampling of a fine
    parcellation onto a coarse grid gives. (Letting only labelled samples vote inflated a
    known 1000 mm³ region to 1953 mm³ on a 2.5 mm grid.)"""
    from scipy import ndimage
    near = ndimage.binary_dilation(atlas.labels > 0, iterations=3)
    idx = np.argwhere(near)
    lab = atlas.labels[tuple(idx.T)]
    w = idx @ atlas.affine[:3, :3].T + atlas.affine[:3, 3]
    sub = warp.map_points(w)
    vox = np.rint((sub - subject_affine[:3, 3]) @ np.linalg.inv(subject_affine[:3, :3]).T).astype(int)
    ok = np.all((vox >= 0) & (vox < np.array(subject_shape)), 1)
    flat = np.ravel_multi_index(vox[ok].T, subject_shape)
    lab = lab[ok]
    nvox = int(np.prod(subject_shape))
    total = np.bincount(flat, minlength=nvox)
    labelled = np.bincount(flat[lab > 0], minlength=nvox)
    nz = lab > 0
    base = int(lab.max()) + 1
    key = flat[nz].astype(np.int64) * base + lab[nz]
    uk, cnt = np.unique(key, return_counts=True)
    vv, ll = uk // base, uk % base
    order = np.lexsort((-cnt, vv))
    vv, ll = vv[order], ll[order]
    first = np.r_[True, vv[1:] != vv[:-1]] if len(vv) else np.zeros(0, bool)
    out = np.zeros(nvox, np.int32)
    maj = labelled[vv[first]] * 2 >= total[vv[first]]
    out[vv[first][maj]] = ll[first][maj]
    out = out.reshape(subject_shape)
    if mask is not None:
        out[~mask.astype(bool)] = 0
    return out

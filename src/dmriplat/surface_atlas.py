"""Surface-based cortical atlases: Schaefer parcels placed with the subject's own cortical surfaces.

Functional parcellations such as Schaefer 2018 (and the Yeo networks they carry) are defined on
the cortical surface (fsaverage). Warping their MNI-volume versions to a subject ignores how the
subject's cortex is folded; placing them with the subject's surfaces does not. This module needs
the subject's white and pial surfaces and a sphere registered to fsaverage, from either:

* TopoFit (BrainNet 0.5.1; Hoopes et al., MIDL 2022), a deep-learning surface reconstruction from
  the T1. dmriplat runs its ``topofit`` command (Neurodesk standalone release; GPL-3.0, called as
  an external program, not included). It writes ``lh/rh.white``, ``pial``, ``mid.white`` and
  ``registration`` (the vertices' positions on the fsaverage sphere) in FreeSurfer format; or
* an existing FreeSurfer or FastSurfer subject folder (``surf/lh.white``, ``lh.pial``,
  ``lh.sphere.reg``), e.g. from ``recon-all`` or fMRIPrep.

Steps, written from the methods (no FreeSurfer or Workbench code is used):

1. Each subject vertex takes the label of the nearest fsaverage vertex on the registered sphere
   (as the TopoFit web app transfers Desikan-Killiany and Wang 2015 labels; FreeSurfer's
   mri_surf2surf does the same mapping with nearest-neighbour or barycentric interpolation).
2. The cortical ribbon of the T1 grid is filled: points are placed at several depths between
   each white and pial vertex, and a voxel inside the ribbon takes the label of the nearest of
   them (what ``wb_command -label-to-volume-mapping -ribbon-constrained`` does with the white and
   pial surfaces as limits).

The atlases come from their published sources when first used: Schaefer 2018 fsaverage
annotations from the CBIG repository (MIT), and FreeSurfer's fsaverage sphere (FreeSurfer
software licence) from the FreeSurfer outputs published with AOMIC-PIOP2 on OpenNeuro.
Neither is redistributed with dmriplat.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SCHAEFER_ANNOT = ("https://raw.githubusercontent.com/ThomasYeoLab/CBIG/master/stable_projects/brain_parcellation/"
                  "Schaefer2018_LocalGlobal/Parcellations/FreeSurfer5.3/fsaverage/label/"
                  "{h}.Schaefer2018_{n}Parcels_{k}Networks_order.annot")
FSAVERAGE_SPHERE = "https://s3.amazonaws.com/openneuro.org/ds002790/derivatives/freesurfer/fsaverage/surf/{h}.sphere.reg"
DEPTHS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)     # fractions of the way from white to pial


@dataclass
class Surfaces:
    """Per hemisphere ('lh', 'rh'): white and pial vertices in scanner RAS (mm), the registered
    sphere (unit vectors), and the source."""
    white: dict
    pial: dict
    sphere: dict
    source: str
    info: dict = field(default_factory=dict)
    faces: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------- inputs
def _faces(path) -> np.ndarray:
    from nibabel.freesurfer import read_geometry
    return np.asarray(read_geometry(str(path))[1], np.int64)


def _read_surface(path) -> tuple[np.ndarray, dict]:
    """FreeSurfer surface → (vertices in scanner RAS, metadata). FreeSurfer stores surface
    ("tkr") coordinates; with the volume information in the file, scanner RAS = tkr + c_ras."""
    from nibabel.freesurfer import read_geometry
    try:
        v, _, meta = read_geometry(str(path), read_metadata=True)
    except Exception:
        v, _ = read_geometry(str(path))
        meta = {}
    v = np.asarray(v, float)
    if "cras" in meta:
        v = v + np.asarray(meta["cras"], float)
    return v, meta


def _read_sphere(path) -> np.ndarray:
    """A registered sphere as unit vectors (its coordinates are not scanner positions)."""
    from nibabel.freesurfer import read_geometry
    return _unit(read_geometry(str(path))[0])


def _unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


def load_freesurfer(subject_dir) -> Surfaces:
    """Surfaces of a FreeSurfer/FastSurfer subject folder."""
    d = Path(subject_dir) / "surf"
    w, p, s, info = {}, {}, {}, {}
    for h in ("lh", "rh"):
        w[h], meta = _read_surface(d / f"{h}.white")
        p[h], _ = _read_surface(d / f"{h}.pial")
        s[h] = _read_sphere(d / f"{h}.sphere.reg")
        info[h] = {"vertices": int(len(w[h])), "c_ras": np.round(meta.get("cras", np.zeros(3)), 3).tolist()}
    return Surfaces(w, p, s, "freesurfer", info, {h: _faces(d / f"{h}.white") for h in ("lh", "rh")})


def load_topofit(out_dir) -> Surfaces:
    """Surfaces written by the ``topofit`` command (lh.white, lh.pial, lh.registration, …)."""
    d = Path(out_dir)
    w, p, s, info = {}, {}, {}, {}
    for h in ("lh", "rh"):
        w[h], meta = _read_surface(d / f"{h}.white")
        p[h], _ = _read_surface(d / f"{h}.pial")
        s[h] = _read_sphere(d / f"{h}.registration")
        info[h] = {"vertices": int(len(w[h])), "c_ras": np.round(meta.get("cras", np.zeros(3)), 3).tolist()}
    return Surfaces(w, p, s, "topofit", info, {h: _faces(d / f"{h}.white") for h in ("lh", "rh")})


def find_topofit() -> str | None:
    exe = shutil.which("topofit")
    if exe:
        return exe
    for c in ("/usr/local/bin/topofit", "/usr/local/lib/neurodesk/topofit/topofit"):
        if os.access(c, os.X_OK):
            return c
    return None


def run_topofit(t1, out_dir, threads: int | None = None, log=print) -> Surfaces:
    """Reconstruct the surfaces with TopoFit (reused when ``out_dir`` already holds them)."""
    out = Path(out_dir)
    if all((out / f"{h}.{s}").exists() for h in ("lh", "rh") for s in ("white", "pial", "registration")):
        log("  TopoFit surfaces found, reusing them")
        return load_topofit(out)
    exe = find_topofit()
    if exe is None:
        raise RuntimeError("TopoFit is not installed: install the Neurodesk TopoFit standalone release "
                           "(Apple silicon: the signed .pkg from the TopoFit web app's Standalone dialog), "
                           "or give a FreeSurfer subject folder instead")
    if out.exists() and any(out.iterdir()):
        shutil.rmtree(out)                          # topofit needs a new or empty folder
    out.parent.mkdir(parents=True, exist_ok=True)
    from .accel import n_workers
    cmd = [exe, str(t1), str(out), "--threads", str(threads or n_workers())]
    log("  " + " ".join(cmd))
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError(f"TopoFit failed ({r.returncode}): {(r.stderr or r.stdout).strip()[-400:]}")
    return load_topofit(out)


# ----------------------------------------------------------------------------- atlases
def atlas_store() -> Path:
    from .parcellation import atlas_dir
    d = Path(atlas_dir()) / "fsaverage"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _get(url: str, dest: Path) -> Path:
    if not dest.exists():
        from .fetch import download
        download(url, dest, log=lambda m: None)
    return dest


def fsaverage_annot(name: str, store: Path | None = None) -> dict:
    """{'lh'|'rh': (vertex labels (163842,), names)} on fsaverage for ``schaefer-N-K``."""
    from nibabel.freesurfer import read_annot
    _, n, k = name.split("-")
    store = store or atlas_store()
    out = {}
    for h in ("lh", "rh"):
        f = _get(SCHAEFER_ANNOT.format(h=h, n=n, k=k), store / f"{h}.Schaefer2018_{n}Parcels_{k}Networks_order.annot")
        lab, _, names = read_annot(str(f))
        out[h] = (np.asarray(lab), [x.decode() if isinstance(x, bytes) else str(x) for x in names])
    return out


def fsaverage_sphere(store: Path | None = None) -> dict:
    store = store or atlas_store()
    return {h: _read_sphere(_get(FSAVERAGE_SPHERE.format(h=h), store / f"{h}.sphere.reg")) for h in ("lh", "rh")}


def transfer(subject_sphere: np.ndarray, fsaverage_sphere_h: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Labels for subject vertices: those of the nearest fsaverage vertex on the sphere."""
    from scipy.spatial import cKDTree
    _, idx = cKDTree(fsaverage_sphere_h).query(_unit(subject_sphere))
    return np.asarray(labels)[idx]


def vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Area-weighted vertex normals, oriented outwards (away from the surface's centre on average)."""
    tri = vertices[faces]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n = np.zeros_like(vertices)
    for k in range(3):
        np.add.at(n, faces[:, k], fn)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    if np.mean(np.sum((vertices - vertices.mean(0)) * n, axis=1)) < 0:
        n = -n
    return n


def inside(vertices: np.ndarray, faces: np.ndarray, shape, affine) -> np.ndarray:
    """Voxels whose centre lies inside a closed surface. The surface is rasterised (points every
    ≤ ⅓ voxel on each triangle) and the enclosed region filled; voxels the surface passes through
    are decided by the side of the surface their centre is on (sign of the offset from the
    nearest vertex along its outward normal), as FreeSurfer's ribbon counts voxel centres."""
    from scipy import ndimage
    from scipy.spatial import cKDTree
    inv = np.linalg.inv(affine)
    tri = vertices[faces]                                           # (F, 3, 3)
    ijk = tri @ inv[:3, :3].T + inv[:3, 3]
    edge = np.max(np.linalg.norm(ijk[:, [1, 2, 0]] - ijk, axis=2), axis=1)
    n = int(np.clip(np.ceil(edge.max() * 3), 2, 40))
    u, v = np.meshgrid(np.linspace(0, 1, n + 1), np.linspace(0, 1, n + 1))
    keep = (u + v) <= 1
    bary = np.stack([1 - u[keep] - v[keep], u[keep], v[keep]], 1)    # (B, 3)
    shell = np.zeros(tuple(shape), bool)
    for s in range(0, len(ijk), 50_000):
        pts = np.einsum("bk,fkd->fbd", bary, ijk[s:s + 50_000]).reshape(-1, 3)
        q = np.rint(pts).astype(np.int64)
        ok = np.all((q >= 0) & (q < np.asarray(shape)), 1)
        shell[tuple(q[ok].T)] = True
    out = ndimage.binary_fill_holes(shell) & ~shell
    g = np.argwhere(shell)
    xyz = g @ affine[:3, :3].T + affine[:3, 3]
    _, i = cKDTree(vertices).query(xyz)
    nrm = vertex_normals(vertices, faces)
    out[tuple(g[np.sum((xyz - vertices[i]) * nrm[i], axis=1) < 0].T)] = True
    return out


def ribbon_mask(surf: Surfaces, shape, affine) -> np.ndarray:
    """Cortical ribbon: inside the pial surface and outside the white surface (both hemispheres).
    Cached on ``surf`` per grid, as every atlas uses the same ribbon."""
    key = (tuple(int(s) for s in shape), np.round(np.asarray(affine, float), 6).tobytes())
    cache = surf.info.setdefault("_ribbon_cache", {})
    if key not in cache:
        rib = np.zeros(tuple(shape), bool)
        for h in ("lh", "rh"):
            rib |= inside(surf.pial[h], surf.faces[h], shape, affine) & ~inside(surf.white[h], surf.faces[h], shape, affine)
        cache.clear()
        cache[key] = rib
    return cache[key]


def ribbon_labels(surf: Surfaces, vertex_labels: dict, shape, affine, tolerance: float | None = None) -> np.ndarray:
    """Fill the cortical ribbon of a grid (``shape``, ``affine``: voxel → scanner RAS) from labelled
    vertices. The ribbon is the voxels inside the pial and outside the white surface (as
    FreeSurfer's ribbon.mgz); each takes the label of the nearest of the points placed at DEPTHS
    between each white and pial vertex. With ``tolerance`` (mm) the ribbon is instead every
    voxel within that distance of a point (no faces needed). Vertices labelled 0 (medial wall)
    leave their voxels unlabelled."""
    from scipy.spatial import cKDTree
    vs = float(np.mean(np.linalg.norm(affine[:3, :3], axis=0)))
    tol = 0.6 * vs if tolerance is None else tolerance
    pts, labs = [], []
    for h in ("lh", "rh"):
        w, p, lab = surf.white[h], surf.pial[h], np.asarray(vertex_labels[h])
        for t in DEPTHS:
            pts.append(w + t * (p - w))
            labs.append(lab)
    # extra points along long white→pial segments so thick cortex has no gaps
    for h in ("lh", "rh"):
        w, p, lab = surf.white[h], surf.pial[h], np.asarray(vertex_labels[h])
        th = np.linalg.norm(p - w, axis=1)
        long_ = th > 2.5 * tol * (len(DEPTHS) - 1)
        if long_.any():
            for t in np.linspace(0.1, 0.9, 9):
                pts.append(w[long_] + t * (p[long_] - w[long_]))
                labs.append(lab[long_])
    P = np.concatenate(pts)
    L = np.concatenate(labs)
    tree = cKDTree(P)
    # voxels inside the bounding box of the points
    inv = np.linalg.inv(affine)
    ijk = P @ inv[:3, :3].T + inv[:3, 3]
    lo = np.maximum(np.floor(ijk.min(0)).astype(int) - 1, 0)
    hi = np.minimum(np.ceil(ijk.max(0)).astype(int) + 2, np.asarray(shape))
    out = np.zeros(tuple(shape), np.int32)
    if surf.faces and tolerance is None:
        # inside pial and outside white; each ribbon voxel takes the nearest depth point's label
        rib = ribbon_mask(surf, shape, affine)
        g = np.argwhere(rib)
        for s in range(0, len(g), 2_000_000):
            gg = g[s:s + 2_000_000]
            _, i = tree.query(gg @ affine[:3, :3].T + affine[:3, 3])
            out[tuple(gg.T)] = L[i]
        return out
    grid = np.stack(np.meshgrid(*[np.arange(lo[a], hi[a]) for a in range(3)], indexing="ij"), -1).reshape(-1, 3)
    for s in range(0, len(grid), 2_000_000):
        g = grid[s:s + 2_000_000]
        xyz = g @ affine[:3, :3].T + affine[:3, 3]
        d, i = tree.query(xyz, distance_upper_bound=tol)
        ok = np.isfinite(d)
        out[tuple(g[ok].T)] = L[i[ok]]
    return out


def node_map(names_by_hemi: dict, nodes: list) -> dict:
    """fsaverage label value → dmriplat node index, matched by parcel name (0 for the medial
    wall and for parcels the atlas does not have)."""
    idx = {nd["name"]: nd["index"] for nd in nodes}
    out = {}
    for h, names in names_by_hemi.items():
        out[h] = np.array([idx.get(n, 0) for n in names], np.int32)
    return out


def cortex_volume(surf: Surfaces, atlas: str, nodes: list, shape, affine, store=None, log=print) -> tuple[np.ndarray, dict]:
    """Cortical node labels (dmriplat node indices) on a grid, placed with the subject's surfaces."""
    if not atlas.startswith("schaefer"):
        raise ValueError(f"surface placement is available for the Schaefer atlases, not {atlas}")
    ann = fsaverage_annot(atlas, store)
    fsph = fsaverage_sphere(store)
    nm = node_map({h: ann[h][1] for h in ann}, nodes)
    vlab, rep = {}, {}
    for h in ("lh", "rh"):
        raw = transfer(surf.sphere[h], fsph[h], ann[h][0])
        raw = np.where(raw < 0, 0, raw)
        vlab[h] = nm[h][np.clip(raw, 0, len(nm[h]) - 1)]
        rep[h] = {"vertices": int(len(raw)), "labelled_fraction": round(float((vlab[h] > 0).mean()), 4),
                  "parcels": int(len(np.unique(vlab[h][vlab[h] > 0])))}
    vol = ribbon_labels(surf, vlab, shape, affine)
    rep["voxels"] = int((vol > 0).sum())
    rep["parcels_in_volume"] = int(len(np.unique(vol[vol > 0])))
    log(f"  {atlas} on the cortical surface ({surf.source}): {rep['parcels_in_volume']} parcels, "
        f"{rep['voxels']} ribbon voxels")
    return vol, rep


def get_surfaces(t1, work_dir, freesurfer_dir=None, log=print) -> Surfaces:
    """FreeSurfer/FastSurfer folder if given, otherwise TopoFit on the T1."""
    if freesurfer_dir:
        log(f"  cortical surfaces from FreeSurfer: {freesurfer_dir}")
        return load_freesurfer(freesurfer_dir)
    log("  cortical surfaces from TopoFit")
    return run_topofit(t1, Path(work_dir) / "topofit", log=log)


# ----------------------------------------------------------------------------- comparison
def dice_per_label(a: np.ndarray, b: np.ndarray) -> dict:
    out = {}
    for v in np.union1d(np.unique(a[a > 0]), np.unique(b[b > 0])):
        x, y = a == v, b == v
        s = x.sum() + y.sum()
        out[int(v)] = float(2 * (x & y).sum() / s) if s else np.nan
    return out


def compare(labels_a: np.ndarray, labels_b: np.ndarray, nodes: list | None = None) -> dict:
    """Agreement of two cortical parcellations on the same grid: per-parcel Dice (median, IQR),
    voxel-wise agreement where both are labelled, and coverage of each."""
    d = dice_per_label(labels_a, labels_b)
    v = np.array([x for x in d.values() if np.isfinite(x)])
    both = (labels_a > 0) & (labels_b > 0)
    names = {nd["index"]: nd["name"] for nd in (nodes or [])}
    worst = sorted(((x, k) for k, x in d.items() if np.isfinite(x)))[:5]
    return {"parcels": int(len(v)), "dice_median": round(float(np.median(v)), 3) if len(v) else None,
            "dice_iqr": [round(float(np.percentile(v, 25)), 3), round(float(np.percentile(v, 75)), 3)] if len(v) else None,
            "same_label_where_both": round(float((labels_a[both] == labels_b[both]).mean()), 3) if both.any() else None,
            "voxels_a": int((labels_a > 0).sum()), "voxels_b": int((labels_b > 0).sum()),
            "lowest": [(names.get(k, str(k)), round(x, 3)) for x, k in worst]}


def surface_distance(a: Surfaces, b: Surfaces) -> dict:
    """Mean and 95th-percentile distance (mm) from each surface's vertices to the nearest vertex of
    the other's (symmetric), for white and pial, both hemispheres."""
    from scipy.spatial import cKDTree
    out = {}
    for kind in ("white", "pial"):
        d = []
        for h in ("lh", "rh"):
            d.append(cKDTree(b.__dict__[kind][h]).query(a.__dict__[kind][h])[0])
            d.append(cKDTree(a.__dict__[kind][h]).query(b.__dict__[kind][h])[0])
        d = np.concatenate(d)
        out[kind] = {"mean_mm": round(float(d.mean()), 3), "p95_mm": round(float(np.percentile(d, 95)), 3)}
    return out


def check(t1, freesurfer_dir, out_dir, atlas="schaefer-400-7", atlas_dir=None, log=print) -> dict:
    """TopoFit against FreeSurfer on the same T1: surface distances, ribbon Dice, and agreement of
    the surface-placed atlas (per-parcel Dice and labels on the sphere-transferred vertices)."""
    import nibabel as nib
    from . import parcellation as parc
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    img = nib.load(str(t1))
    shape, aff = img.shape[:3], img.affine
    fs = load_freesurfer(freesurfer_dir)
    tf = run_topofit(t1, Path(out_dir) / "topofit", log=log)
    rep = {"surface_distance": surface_distance(tf, fs)}
    ra, rb = ribbon_mask(tf, shape, aff), ribbon_mask(fs, shape, aff)
    rep["ribbon_dice"] = round(float(2 * (ra & rb).sum() / max(ra.sum() + rb.sum(), 1)), 3)
    At = parc.combined_atlas(atlas, None, None, atlas_dir)
    va, _ = cortex_volume(tf, atlas, At.nodes, shape, aff, log=log)
    vb, _ = cortex_volume(fs, atlas, At.nodes, shape, aff, log=log)
    rep["atlas"] = {"name": atlas, **compare(va, vb, At.nodes)}
    nib.save(nib.Nifti1Image(va, aff), str(Path(out_dir) / f"T1w_atlas-{atlas}_desc-topofit.nii.gz"))
    nib.save(nib.Nifti1Image(vb, aff), str(Path(out_dir) / f"T1w_atlas-{atlas}_desc-freesurfer.nii.gz"))
    (Path(out_dir) / "topofit_vs_freesurfer.json").write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    return rep


def main(argv=None) -> int:
    import argparse
    import nibabel as nib
    ap = argparse.ArgumentParser(prog="dmri-surfatlas", description=(
        "Schaefer parcels placed with the subject's cortical surfaces (TopoFit or FreeSurfer), and a comparison "
        "with dmriplat's MNI-warped version."))
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="surface-placed atlas on the T1 grid")
    r.add_argument("t1")
    r.add_argument("-o", "--out", required=True)
    r.add_argument("--atlas", default="schaefer-400-7")
    r.add_argument("--freesurfer", help="FreeSurfer/FastSurfer subject folder (otherwise TopoFit runs)")
    r.add_argument("--compare", help="a label volume on the same grid (e.g. dmriplat's T1w_atlas-<atlas>.nii.gz)")
    r.add_argument("--atlas-dir", help="dmriplat atlas folder (default: the installed one)")
    r.add_argument("--subcortex", default="tian-s1", help="as for the connectome, so node numbers match ('' for none)")
    r.add_argument("--cerebellum", default="suit")
    c = sub.add_parser("check", help="TopoFit against a FreeSurfer run of the same T1")
    c.add_argument("t1")
    c.add_argument("freesurfer", help="FreeSurfer/FastSurfer subject folder made from this T1")
    c.add_argument("-o", "--out", required=True)
    c.add_argument("--atlas", default="schaefer-400-7")
    c.add_argument("--atlas-dir")
    a = ap.parse_args(argv)
    from . import parcellation as parc
    if a.cmd == "check":
        Path(a.out).mkdir(parents=True, exist_ok=True)
        print(json.dumps(check(a.t1, a.freesurfer, a.out, a.atlas, a.atlas_dir), indent=1))
        return 0
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    img = nib.load(a.t1)
    surf = get_surfaces(a.t1, out, a.freesurfer)
    At = parc.combined_atlas(a.atlas, a.subcortex or None, a.cerebellum or None, a.atlas_dir)
    vol, rep = cortex_volume(surf, a.atlas, At.nodes, img.shape[:3], img.affine)
    f = out / f"T1w_atlas-{a.atlas}_desc-surface.nii.gz"
    nib.save(nib.Nifti1Image(vol, img.affine), str(f))
    rep["file"] = str(f)
    rep["surfaces"] = {"source": surf.source, **{k: v for k, v in surf.info.items() if not k.startswith("_")}}
    if a.compare:
        ref = np.asarray(nib.load(a.compare).dataobj).astype(np.int32)
        cort = {nd["index"] for nd in At.nodes if nd["structure"] == "cortex"}
        ref = np.where(np.isin(ref, list(cort)), ref, 0)
        rep["comparison"] = compare(vol, ref, At.nodes)
        print(json.dumps(rep["comparison"], indent=1))
    (out / f"surface_atlas_{a.atlas}.json").write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    print(f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

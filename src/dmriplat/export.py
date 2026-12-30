"""Export a study's results for analysis in other software (SPM, FSL, R, Python, SPSS, JASP…).

dmriplat does not do group statistics itself; it hands over clean, documented data:

* **Maps in MNI space** — every scalar map of each scan (DTI FA, MD, AD, RD; DKI, free water,
  NODDI… from ``dmri-micro``), its brain mask and its T1, resampled onto one MNI grid
  (ICBM152 2009b nonlinear asymmetric, the template dmriplat registers T1 images to) through
  the scan's own nonlinear T1 → template warp and its T1 → diffusion registration: one
  interpolation from the diffusion grid, no intermediate resampling. Named in the BIDS
  derivatives style (``sub-X_ses-Y_space-MNI152NLin2009bAsym_res-2_param-FA_dwimap.nii.gz``),
  ready for voxel-wise analysis (FSL randomise, SPM, nilearn). Group mean, standard deviation
  and coverage images, and a check of each scan's alignment with the group, come with them.
* **CSV tables** — ``measures.csv`` (one row per scan: participant columns and every scalar
  measure: whole-brain, white-matter microstructure, bundle means, connectome graph measures,
  cerebellar tracts, quality), with ``measures_dictionary.csv`` describing each column;
  ``tract_profiles.csv`` (each bundle node by node); ``regions.csv`` (mean of each map in each
  region of each atlas, in the scan's own space); ``nodal_measures.csv``; one CSV per connectome
  matrix with region names; ``scans.csv`` (what was exported for each scan, and why not).

    dmri-export ~/dmriplat_workspace                      # analysis sample → workspace/export
    dmri-export ~/dmriplat_workspace --res 1 --maps FA MD NODDI_NDI
    dmri-export ~/dmriplat_workspace --no-maps            # tables only
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

SPACE = "MNI152NLin2009bAsym"
# the template's bounding box in MNI mm (dmriplat's ICBM152 2009b T1, 0.5 mm grid)
GRID_ORIGIN = (-98.0, -134.0, -72.0)
GRID_EXTENT = (196.0, 232.0, 188.0)
FAMILIES = ("whole-brain", "microstructure", "bundles", "fibre clusters", "connectome", "cerebellum", "regions", "quality")
TENSOR_MAPS = ("FA", "MD", "AD", "RD")
UNITS = {"MD": "mm²/s", "AD": "mm²/s", "RD": "mm²/s", "FW_MD": "mm²/s", "DKI_MD": "mm²/s", "DKI_AD": "mm²/s",
         "DKI_RD": "mm²/s"}


# ----------------------------------------------------------------------------- small helpers
def _json(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception:
        return {}


def _num(v):
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def _version() -> str:
    try:
        from . import __version__
        return __version__
    except Exception:
        return "unknown"


def _tsv(path: Path) -> list:
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    if not lines:
        return []
    cols = lines[0].split("\t")
    return [dict(zip(cols, ln.split("\t"))) for ln in lines[1:] if ln.strip()]


def column_name(key: str) -> str:
    """A column name every package accepts (SPSS: letters, digits, _; ≤ 64 characters)."""
    c = re.sub(r"[^A-Za-z0-9]+", "_", key).strip("_")
    if not c or not c[0].isalpha():
        c = "m_" + c
    return c[:64]


def bids_prefix(participant: str, session: str, scan: str) -> tuple:
    """(file prefix, folder) in BIDS style: sub-X[_ses-Y]; the scan id where that is not unique."""
    p = re.sub(r"[^A-Za-z0-9]", "", participant) or re.sub(r"[^A-Za-z0-9]", "", scan)
    s = re.sub(r"[^A-Za-z0-9]", "", session or "")
    pre = f"sub-{p}" + (f"_ses-{s}" if s else "")
    folder = Path(f"sub-{p}") / (f"ses-{s}" if s else "") / "dwi"
    return pre, folder


def _resolve(path, out: Path, sub: str) -> Path | None:
    """A file named in pipeline.json; the workspace may have been moved since."""
    if not path:
        return None
    p = Path(path)
    if p.exists():
        return p
    q = out / sub / p.name
    return q if q.exists() else None


# ----------------------------------------------------------------------------- what a scan has
def scan_maps(out_dir, addons: bool = True) -> dict:
    """{map name: path} of the scalar diffusion maps of one scan, plus "mask"; with the maps of add-ons
    (as addon_module_file) unless ``addons`` is False."""
    out = Path(out_dir)
    st = _json(out / "pipeline.json").get("steps", {})
    t = st.get("tensor", {}) if isinstance(st.get("tensor"), dict) else {}
    maps = {}
    for k in TENSOR_MAPS + ("mask",):
        p = _resolve(t.get(k), out, "TENSOR")
        if p is None and (out / "TENSOR").is_dir():
            hits = sorted((out / "TENSOR").glob(f"*_{k}.nii.gz"))
            p = hits[0] if hits else None
        if p is not None:
            maps[k] = p
    for mj in sorted((out / "MICRO").glob("*_micro.json")) if (out / "MICRO").is_dir() else []:
        stem = mj.name[: -len("_micro.json")]
        for k in (_json(mj).get("maps") or {}):
            f = mj.parent / f"{stem}_{k}.nii.gz"
            if f.exists() and k not in maps:
                maps[k] = f
    if addons:
        from .addons import results
        for r in results(out):
            for o in r["outputs"]:
                if o["type"] == "map":
                    maps.setdefault(addon_key(r, o), Path(o["path"]))
    return maps


def addon_key(r: dict, o: dict) -> str:
    """A short name for one output of an add-on, safe in file names and columns."""
    return re.sub(r"[^A-Za-z0-9]+", "-", f"{r['addon']}-{re.sub(r'[.].*', '', Path(o['file']).name)}").strip("-")


def t1_route(out_dir):
    """The scan's T1 → template warp folder (T1w_template_warp.npz, T1w_to_dwi_world.txt), or None."""
    out = Path(out_dir)
    cands = [out / "CONNECTOME" / "T1"] + sorted(p.parent for p in out.glob("*/T1/T1w_template_warp.npz")) \
        + sorted(p.parent for p in out.glob("*/T1w_template_warp.npz"))
    for d in cands:
        if (d / "T1w_template_warp.npz").exists() and (d / "T1w_to_dwi_world.txt").exists():
            return d
    return None


def kurtosis_repair(out_dir):
    """How the scan's kurtosis maps were made: "repaired", "not repaired", or None without them."""
    for mj in sorted((Path(out_dir) / "MICRO").glob("*_micro.json")):
        run = ((_json(mj).get("plan") or {}).get("run") or {})
        if "dki" in run:
            return "repaired" if ((run["dki"] or {}).get("repair") or {}).get("on") else "not repaired"
    return None


def scan_measures(out_dir, row: dict | None = None) -> dict:
    """{key: (family, label, value)} for one scan, from the files its pipeline wrote."""
    out = Path(out_dir)
    m = {}

    def put(fam, key, label, v):
        v = _num(v)
        if v is not None:
            m[key] = (fam, label, v)
    st = _json(out / "pipeline.json").get("steps", {})
    t = st.get("tensor") if isinstance(st.get("tensor"), dict) else {}
    tr = _json(_resolve(t.get("report"), out, "TENSOR") or "")
    put("whole-brain", "FA_median_brain", "FA, brain median", tr.get("FA_median_brain"))
    put("whole-brain", "MD_median_WM", "MD, white-matter median (mm²/s)", tr.get("MD_median_white_matter_mm2_s"))
    for mj in sorted((out / "MICRO").glob("*_micro.json")) if (out / "MICRO").is_dir() else []:
        for k, v in (_json(mj).get("maps") or {}).items():
            put("microstructure", f"WM_{k}", f"{k.replace('_', ' ')}, white-matter median (white matter: DTI FA > 0.4)",
                (v or {}).get("WM_median"))
    for tj in sorted((out / "TRACTOMETRY").glob("*/tractometry.json")) if (out / "TRACTOMETRY").is_dir() else []:
        src = tj.parent.name
        for b, s in (_json(tj).get("bundles") or {}).items():
            if "status" in s:
                continue
            for k, v in s.items():
                if k.startswith("mean_") and k != "mean_length_mm":
                    put("bundles", f"bundle:{src}:{b}:{k[5:]}", f"{b}: mean {k[5:]} along the bundle ({src})", v)
    cj = _json(out / "CONNECTOME" / "connectome.json")
    for a, g in (cj.get("atlases") or {}).items():
        for k in ("global_efficiency", "characteristic_path_length", "mean_clustering", "modularity_Q", "density"):
            put("connectome", f"connectome:{a}:{k}", f"{k.replace('_', ' ')} of the {a} connectome", (g or {}).get(k))
    for r in _tsv(out / "CEREBELLUM" / "cerebellar_bundles.tsv"):
        if r.get("flag"):
            continue                       # too few streamlines or very asymmetric: not used
        for c, v in r.items():
            if c.startswith("mean_") and c != "mean_length_mm":
                put("cerebellum", f"cerebellum:{r['bundle']}:{c[5:]}", f"{r.get('name') or r['bundle']}: mean {c[5:]}", v)
    for r in _tsv(out / "FIBRE_CLUSTERS" / "tracts.tsv"):
        for c, v in r.items():             # empty for tracts with too few streamlines
            if c.startswith("mean_") and c != "mean_length_mm":
                put("fibre clusters", f"cluster:{r['tract']}:{c[5:]}", f"{r['name']} ({r['tract']}): mean {c[5:]} (fibre clusters)", v)
    for r in _tsv(out / "REGIONS" / "regions.tsv"):
        for c, v in r.items():
            if c.startswith("mean_"):
                put("regions", f"region:{r['region']}:{c[5:]}", f"{r['region']}: mean {c[5:]} (region found on the b0 image)", v)
    for k, lbl in (("mean_fd_mm", "head motion: mean framewise displacement (mm)"),
                   ("max_translation_mm", "head motion: largest translation (mm)"),
                   ("outlier_slices_pct", "slice dropouts replaced (% of slices)"), ("snr_b0", "signal-to-noise ratio (b0)"),
                   ("brain_volume_ml", "brain mask volume (ml)")):
        put("quality", f"qa:{k}", lbl, (row or {}).get(k))
    return m


def sample_rows(ws, sample: str = "analysis") -> tuple:
    """(rows, metadata columns): "analysis" = the Study tab's analysis sample; "processed" = every
    processed scan not excluded."""
    from .cohort import cohort
    c = cohort(ws)
    if sample == "analysis":
        rows = [r for r in c["rows"] if r["in_sample"]]
    elif sample == "processed":
        rows = [r for r in c["rows"] if r["state"] == "processed"
                and (r.get("decision") or {}).get("decision") != "exclude"]
    else:
        raise ValueError("sample must be 'analysis' or 'processed'")
    return rows, c.get("metadata_columns") or []


# ----------------------------------------------------------------------------- MNI grid and warping
def mni_grid(res: float = 2.0) -> tuple:
    """(shape, affine) of the export grid: the template's box, integer MNI coordinates."""
    res = float(res)
    shape = tuple(int(round(e / res)) + 1 for e in GRID_EXTENT)
    aff = np.diag([res, res, res, 1.0])
    aff[:3, 3] = GRID_ORIGIN
    return shape, aff


class ScanToMNI:
    """Where each MNI grid voxel lies in the scan: template → T1 (the nonlinear warp written when
    the T1 was processed) → diffusion space (rigid T1 → DWI registration)."""

    def __init__(self, route_dir, shape, affine, slab: int = 16):
        from .t1seg import load_warp
        d = Path(route_dir)
        self.warp = load_warp(d / "T1w_template_warp.npz")
        self.T = np.loadtxt(d / "T1w_to_dwi_world.txt")
        self.shape, self.affine, self.slab = tuple(shape), np.asarray(affine, float), slab
        self._t1 = self._dwi = None

    def _points(self):
        X, Y, Z = self.shape
        t1 = np.empty((X, Y, Z, 3), np.float32)
        for z0 in range(0, Z, self.slab):
            z1 = min(Z, z0 + self.slab)
            ijk = np.indices((X, Y, z1 - z0), dtype=float).reshape(3, -1).T
            ijk[:, 2] += z0
            p = ijk @ self.affine[:3, :3].T + self.affine[:3, 3]
            t1[:, :, z0:z1] = self.warp.map_points(p).reshape(X, Y, z1 - z0, 3)
        self._t1 = t1
        T = self.T
        self._dwi = (t1.reshape(-1, 3) @ T[:3, :3].T.astype(np.float32) + T[:3, 3].astype(np.float32)).reshape(t1.shape)

    def world(self, space: str = "dwi") -> np.ndarray:
        if self._t1 is None:
            self._points()
        return self._dwi if space == "dwi" else self._t1

    def sample(self, data, data_affine, space: str = "dwi", order: int = 1, cval=np.nan) -> np.ndarray:
        """``data`` (on its own grid, affine ``data_affine``) on the MNI grid."""
        w = self.world(space)
        inv = np.linalg.inv(np.asarray(data_affine, float))
        out = np.empty(self.shape, np.float32)
        data = np.asarray(data, np.float32)
        for z0 in range(0, self.shape[2], self.slab):
            z1 = min(self.shape[2], z0 + self.slab)
            p = w[:, :, z0:z1].reshape(-1, 3).astype(float)
            v = p @ inv[:3, :3].T + inv[:3, 3]
            out[:, :, z0:z1] = ndimage.map_coordinates(data, v.T, order=order, cval=cval, mode="constant",
                                                       prefilter=False).reshape(self.shape[0], self.shape[1], z1 - z0)
        return out


def _load(path):
    import nibabel as nib
    im = nib.load(str(path))
    a = np.asarray(im.dataobj, np.float32)
    return (a[..., 0] if a.ndim == 4 else a), im.affine


def _save(arr, affine, path, dtype=np.float32, description=""):
    import nibabel as nib
    path.parent.mkdir(parents=True, exist_ok=True)
    img = nib.Nifti1Image(np.asarray(arr, dtype), affine)
    img.header.set_xyzt_units("mm")
    img.set_qform(affine, code=4)          # 4 = MNI152
    img.set_sform(affine, code=4)
    if description:
        img.header["descrip"] = description[:79].encode()
    nib.save(img, str(path))


def export_maps(rows, dest, res: float = 2.0, maps=None, log=print) -> list:
    """Warp each scan's maps to MNI. Returns one record per scan (what was written, or why not)."""
    dest = Path(dest)
    shape, aff = mni_grid(res)
    tag = f"space-{SPACE}_res-{int(res) if float(res).is_integer() else res}"
    want = set(maps) if maps else None
    sums, sqs, cnt = {}, {}, {}
    coverage = np.zeros(shape, np.float32)
    tis = _template_on_grid(shape, aff, "human_tissue.nii.gz", labels=True)
    wm_tpl = None if tis is None else tis == 1          # CHA level-0 white matter
    recs = []
    for i, r in enumerate(rows):
        out, rec = Path(r["out"]), {"scan": r["scan"], "maps_written": [], "route": ""}
        recs.append(rec)
        pre, folder = bids_prefix(r["participant"], r["session"], r["scan"])
        avail = scan_maps(out)
        route = t1_route(out)
        if route is None:
            rec["maps_note"] = "no T1 registration to the template: process the scan with a T1 to export maps in MNI space"
            log(f"  {r['scan']}: skipped ({rec['maps_note']})")
            continue
        if "mask" not in avail:
            rec["maps_note"] = "no brain mask (tensor step not run)"
            log(f"  {r['scan']}: skipped (no tensor maps)")
            continue
        t0 = time.time()
        rec["route"] = "T1 → template warp (nonlinear) + T1 → DWI (rigid)"
        reg = _json(route / "t1.json").get("registration") or {}
        last = reg.get("pass2") or reg.get("pass1") or {}
        rec["t1_template_correlation"] = last.get("nonlinear_correlation")
        if last and not last.get("method"):                 # demons, before 0.35.0
            rec["maps_note"] = ("aligned to MNI by dmriplat 0.34 or older, with a weaker method: process this scan again "
                                "before combining it with others")
            log(f"  [WARNING] {r['scan']}: {rec['maps_note']}")
        M = ScanToMNI(route, shape, aff)
        m, maff = _load(avail["mask"])
        mask = M.sample(m > 0, maff, order=1, cval=0) > 0.5
        coverage += mask
        base = dest / folder
        _save(mask, aff, base / f"{pre}_{tag}_desc-brain_mask.nii.gz", np.uint8, "dmriplat brain mask, MNI")
        t1 = route / "T1w_n4.nii.gz"
        t1w = None
        if t1.exists():
            a, aa = _load(t1)
            t1w = np.nan_to_num(M.sample(a, aa, space="t1", order=1, cval=0))
            _save(t1w, aff, base / f"{pre}_{tag}_T1w.nii.gz", description="dmriplat T1 (bias corrected), MNI")
        fa_mni = None
        for name, path in avail.items():
            if name == "mask" or (want is not None and name not in want):
                continue
            a, aa = _load(path)
            w = M.sample(a, aa, order=1)
            w = np.where(mask & np.isfinite(w), w, 0).astype(np.float32)
            _save(w, aff, base / f"{pre}_{tag}_param-{name}_dwimap.nii.gz", description=f"dmriplat {name}, MNI")
            rec["maps_written"].append(name)
            if name == "FA":
                fa_mni = w
            sums.setdefault(name, np.zeros(shape, np.float64))
            sqs.setdefault(name, np.zeros(shape, np.float64))
            cnt.setdefault(name, np.zeros(shape, np.float32))
            sums[name] += np.where(mask, w, 0)
            sqs[name] += np.where(mask, w.astype(np.float64) ** 2, 0)
            cnt[name] += mask
        rec["folder"] = str(folder)
        rec["prefix"] = f"{pre}_{tag}"
        fa_src = avail.get("FA")
        if fa_mni is None and fa_src is not None:       # FA not exported: still used for the check
            a, aa = _load(fa_src)
            fa_mni = np.where(mask, np.nan_to_num(M.sample(a, aa, order=1)), 0)
        if fa_mni is not None:
            wm_sub = None
            pve = route / "T1w_pve_csf-gm-wm.nii.gz"
            if pve.exists():
                import nibabel as nib
                pim = nib.load(str(pve))
                wm_sub = M.sample(np.asarray(pim.dataobj, np.float32)[..., 2], pim.affine, space="t1", order=1, cval=0)
                core = ndimage.binary_erosion(mask, iterations=2)
                if core.sum() > 100:
                    rec["fa_t1_wm_correlation"] = round(float(np.corrcoef(fa_mni[core], wm_sub[core])[0, 1]), 3)
            try:
                fig = dest / "figures" / f"{pre}_{tag}_alignment.png"
                _check_figure(t1w, fa_mni, wm_sub, wm_tpl, aff, fig, f"{r['scan']}: alignment check")
                rec["figure"] = str(fig.relative_to(dest))
            except Exception as exc:  # a figure must never stop the export
                log(f"  alignment figure not written: {exc}")
        log(f"  {r['scan']} ({i + 1}/{len(rows)}): {len(rec['maps_written'])} maps in MNI space, {time.time() - t0:.0f} s")
    n = sum(1 for r in recs if r["maps_written"] or r["route"])
    if n:
        g = dest / "group"
        _save(coverage / n, aff, g / f"{tag}_desc-coverage_mask.nii.gz",
              description="fraction of scans with brain here")
        for name in sums:
            c = np.maximum(cnt[name], 1)
            mean = sums[name] / c
            sd = np.sqrt(np.maximum(sqs[name] / c - mean ** 2, 0)) * np.sqrt(c / np.maximum(c - 1, 1))
            ok = cnt[name] >= max(1, 0.5 * n)
            _save(np.where(ok, mean, 0), aff, g / f"{tag}_param-{name}_desc-mean_dwimap.nii.gz")
            _save(np.where(ok & (cnt[name] > 1), sd, 0), aff, g / f"{tag}_param-{name}_desc-sd_dwimap.nii.gz")
        tpl = _template_on_grid(shape, aff)
        if tpl is not None:
            _save(tpl, aff, g / f"{tag}_desc-template_T1w.nii.gz", description="ICBM152 2009b T1 template")
        _alignment_check(recs, dest, tag, coverage / n, log)
        _flag_low(recs, "fa_t1_wm_correlation", "FA fits its own T1 white matter less well than the other scans", log)
    return recs


def _template_on_grid(shape, aff, name: str = "human_T1w.nii.gz", labels: bool = False):
    """dmriplat's template T1 (or, ``labels``, its tissue map) on the export grid; None if not installed."""
    try:
        from .t1seg import template_dir
        a, ta = _load(Path(template_dir()) / name)
    except Exception:
        return None
    ijk = np.indices(shape, dtype=float).reshape(3, -1).T
    v = (ijk @ aff[:3, :3].T + aff[:3, 3]) @ np.linalg.inv(ta)[:3, :3].T + np.linalg.inv(ta)[:3, 3]
    if labels:
        return ndimage.map_coordinates(a, v.T, order=0, cval=0).reshape(shape)
    sm = ndimage.gaussian_filter(a, 0.5 * aff[0, 0] / abs(ta[0, 0])) if aff[0, 0] > abs(ta[0, 0]) else a
    return ndimage.map_coordinates(sm, v.T, order=1, cval=0).reshape(shape).astype(np.float32)


CHECK_SLICES_MNI = (12.0, -10.0, -18.0)   # axial z, coronal y, sagittal x (mm)


def _check_figure(t1, fa, wm_sub, wm_tpl, aff, path: Path, title: str) -> None:
    """Two rows: the scan's T1 in MNI with the template's white-matter outline (T1 → MNI warp),
    and its FA with the outline of its own T1 white matter (T1 → diffusion registration)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    res, o = aff[0, 0], aff[:3, 3]
    z, y, x = (int(round((CHECK_SLICES_MNI[0] - o[2]) / res)), int(round((CHECK_SLICES_MNI[1] - o[1]) / res)),
               int(round((CHECK_SLICES_MNI[2] - o[0]) / res)))
    sl = [(slice(None), slice(None), z), (slice(None), y, slice(None)), (x, slice(None), slice(None))]
    fig, ax = plt.subplots(2, 3, figsize=(10.5, 7.4))
    for j, s in enumerate(sl):
        if t1 is not None:
            ax[0, j].imshow(np.rot90(t1[s]), cmap="gray")
        if wm_tpl is not None:
            ax[0, j].contour(np.rot90(wm_tpl[s].astype(float)), [0.5], colors="orange", linewidths=0.8)
        ax[1, j].imshow(np.rot90(fa[s]), cmap="gray", vmin=0, vmax=0.8)
        if wm_sub is not None:
            ax[1, j].contour(np.rot90(wm_sub[s]), [0.5], colors="cyan", linewidths=0.8)
        for k in (0, 1):
            ax[k, j].axis("off")
    ax[0, 0].set_title("T1 in MNI + template white matter (orange)\nchecks the T1 → MNI warp", loc="left", fontsize=9)
    ax[1, 0].set_title("FA in MNI + this scan's own T1 white matter (cyan)\nchecks the T1 → diffusion registration",
                       loc="left", fontsize=9)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(path), dpi=80)
    plt.close(fig)


def _flag_low(recs, key, what, log, floor=None):
    """Flag scans whose ``key`` is far below the others (robust z < −3.5) or below ``floor``."""
    v = [r for r in recs if r.get(key) is not None]
    if len(v) < 3 and floor is None:
        return
    cc = np.array([r[key] for r in v])
    med = float(np.median(cc)) if len(v) else 0.0
    mad = max(float(np.median(np.abs(cc - med))) * 1.4826, 0.01) if len(v) else 0.01
    for r in v:
        if (len(v) >= 3 and (med - r[key]) / mad > 3.5) or (floor is not None and r[key] < floor):
            note = f"{what} ({key} {r[key]}, median {med:.3f}): check its alignment figure"
            r["maps_note"] = (r["maps_note"] + "; " if r.get("maps_note") else "") + note
            log(f"  [check] {r['scan']}: {note}")


def _alignment_check(recs, dest, tag, cov, log):
    """Each scan's FA against the mean FA of the other scans, inside the brain of ≥ 90 % of
    scans: a low value points to a misregistered scan (look at its T1 and FA in MNI)."""
    paths = [(r, dest / r["folder"] / f"{r['prefix']}_param-FA_dwimap.nii.gz") for r in recs
             if "FA" in r["maps_written"]]
    if len(paths) < 3:
        return
    roi = cov >= 0.9
    vals = np.stack([_load(p)[0][roi] for _, p in paths])
    tot = vals.sum(0)
    for k, (r, _) in enumerate(paths):
        others = (tot - vals[k]) / (len(paths) - 1)
        r["fa_group_correlation"] = round(float(np.corrcoef(vals[k], others)[0, 1]), 3)
    cc = np.array([r["fa_group_correlation"] for r, _ in paths])
    med = float(np.median(cc))
    mad = max(float(np.median(np.abs(cc - med))) * 1.4826, 0.01)
    for r, _ in paths:
        if (med - r["fa_group_correlation"]) / mad > 3.5 or r["fa_group_correlation"] < 0.7:
            note = f"FA agrees less with the group than the other scans (fa_group_correlation {r['fa_group_correlation']}): check its alignment figure"
            r["maps_note"] = (r["maps_note"] + "; " if r.get("maps_note") else "") + note
            log(f"  [check] {r['scan']}: FA correlation with the group {r['fa_group_correlation']} (median {med:.3f})")


# ----------------------------------------------------------------------------- tables
def _write_csv(path: Path, header: list, rows) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow(["" if v is None else v for v in r])
            n += 1
    return n


def _region_names(nodes_tsv: Path) -> dict:
    return {int(r["index"]): r for r in _tsv(nodes_tsv) if str(r.get("index", "")).isdigit()}


def region_means(out_dir, maps: dict, log=lambda m: None, only: str | None = None) -> list:
    """Mean and median of each map in each region of each atlas the scan has, in the scan's own
    space (the atlas on the T1 grid, the map read at each atlas voxel, inside the brain mask);
    ``only``: one atlas."""
    out = Path(out_dir)
    atl = []
    t1d = t1_route(out)
    if t1d is not None:
        for f in sorted(t1d.glob("T1w_atlas-*_space-dwi.nii.gz")):
            a = f.name[len("T1w_atlas-"): -len("_space-dwi.nii.gz")]
            atl.append((a, f, out / "CONNECTOME" / a / "nodes.tsv"))
    for f in sorted((out / "CEREBELLUM").glob("T1w_cerebellum-*_space-dwi.nii.gz")) if (out / "CEREBELLUM").is_dir() else []:
        a = f.name[len("T1w_"): -len("_space-dwi.nii.gz")]
        atl.append((a, f, out / "CEREBELLUM" / f"{a}_nodes.tsv"))
    if only:
        atl = [x for x in atl if x[0] == only]
    if not atl or "mask" not in maps:
        return []
    loaded = {k: _load(p) for k, p in maps.items()}
    m, maff = loaded.pop("mask")
    rows = []
    for a, f, ntsv in atl:
        lab, laff = _load(f)
        lab = np.rint(lab).astype(np.int64)
        ijk = np.argwhere(lab > 0)
        if not len(ijk):
            continue
        L = lab[tuple(ijk.T)]
        world = ijk @ laff[:3, :3].T + laff[:3, 3]
        names = _region_names(ntsv)
        vox_ml = abs(float(np.linalg.det(laff[:3, :3]))) / 1000
        vm = world @ np.linalg.inv(maff)[:3, :3].T + np.linalg.inv(maff)[:3, 3]
        inside = ndimage.map_coordinates(m, vm.T, order=0, cval=0) > 0
        labels = np.unique(L)
        nlab = np.bincount(L, minlength=labels.max() + 1)
        nin = np.bincount(L[inside], minlength=labels.max() + 1)
        for k, (d, daff) in loaded.items():
            v = world @ np.linalg.inv(daff)[:3, :3].T + np.linalg.inv(daff)[:3, 3]
            vals = ndimage.map_coordinates(d, v.T, order=1, cval=np.nan)
            ok = inside & np.isfinite(vals)
            order = np.argsort(L[ok], kind="stable")
            Ls, vs = L[ok][order], vals[ok][order]
            bounds = np.searchsorted(Ls, labels)
            ends = np.searchsorted(Ls, labels, side="right")
            for li, b0, b1 in zip(labels, bounds, ends):
                nd = names.get(int(li), {})
                seg = vs[b0:b1]
                rows.append([a, int(li), nd.get("name", f"region_{li}"), nd.get("hemisphere", ""), k,
                             round(float(seg.mean()), 7) if len(seg) else None,
                             round(float(np.median(seg)), 7) if len(seg) else None, int(len(seg)),
                             round(float(nlab[li] * vox_ml), 3), round(float(nin[li] / max(nlab[li], 1)), 3)])
    return rows


def export_tables(rows, meta_cols, dest, log=print) -> dict:
    """All CSV tables. Returns {file name: number of data rows}."""
    tab = Path(dest) / "tables"
    written = {}
    ids = lambda r: [r["scan"], r["participant"], r["session"]]  # noqa: E731
    # 1. measures: one row per scan
    per, catalog = {}, {}
    for r in rows:
        mm = scan_measures(r["out"], r)
        per[r["scan"]] = mm
        for k, (fam, lbl, _) in mm.items():
            catalog.setdefault(k, (fam, lbl))
    keys = sorted(catalog, key=lambda k: (FAMILIES.index(catalog[k][0]), k))
    cols, seen = [], set()
    for k in keys:
        c = column_name(k)
        while c in seen:
            c = c[:60] + f"_{len(seen) % 1000}"
        seen.add(c)
        cols.append(c)
    meta_names = [column_name(c) for c in meta_cols]
    header = ["scan", "participant", "session"] + meta_names + cols
    written["measures.csv"] = _write_csv(tab / "measures.csv", header, (
        ids(r) + [(r.get("metadata") or {}).get(c) for c in meta_cols] + [per[r["scan"]].get(k, (0, 0, None))[2] for k in keys]
        for r in rows))
    dic = [["scan", "id", "scan identifier in the dmriplat workspace", ""],
           ["participant", "id", "participant (sub-…)", ""], ["session", "id", "session (ses-…), empty if none", ""]]
    dic += [[mn, "participant", f"from the participant table: {c}", ""] for mn, c in zip(meta_names, meta_cols)]
    dic += [[c, catalog[k][0], catalog[k][1], sum(1 for r in rows if k in per[r["scan"]])] for c, k in zip(cols, keys)]
    written["measures_dictionary.csv"] = _write_csv(tab / "measures_dictionary.csv",
                                                    ["column", "family", "description", "n_scans_with_value"], dic)
    # 2. tract profiles, long
    def prof():
        for r in rows:
            out = Path(r["out"])
            srcs = [(p.parent.name, p) for p in sorted(out.glob("TRACTOMETRY/*/profiles.tsv"))]
            if (out / "CEREBELLUM" / "cerebellar_profiles.tsv").exists():
                srcs.append(("cerebellum", out / "CEREBELLUM" / "cerebellar_profiles.tsv"))
            for src, p in srcs:
                for d in _tsv(p):
                    yield ids(r) + [src, d.get("bundle"), d.get("metric"), d.get("node"), d.get("value"),
                                    d.get("streamlines"), d.get("ok")]
    written["tract_profiles.csv"] = _write_csv(tab / "tract_profiles.csv", [
        "scan", "participant", "session", "source", "bundle", "metric", "node", "value", "streamlines", "ok"], prof())
    # 3. regions
    def reg():
        for i, r in enumerate(rows):
            mp = {k: v for k, v in scan_maps(r["out"]).items()}
            for x in region_means(r["out"], mp, log):
                yield ids(r) + x
            log(f"  region means: {r['scan']} ({i + 1}/{len(rows)})")
    written["regions.csv"] = _write_csv(tab / "regions.csv", [
        "scan", "participant", "session", "atlas", "region", "region_name", "hemisphere", "metric", "mean", "median",
        "voxels", "volume_ml", "fraction_in_dwi_brain_mask"], reg())
    # 4. nodal measures and connectome matrices
    nod, nmat = [], 0
    for r in rows:
        out = Path(r["out"])
        pre, _ = bids_prefix(r["participant"], r["session"], r["scan"])
        dirs = [d for d in sorted((out / "CONNECTOME").glob("*/")) if (d / "nodes.tsv").exists()] if (out / "CONNECTOME").is_dir() else []
        dirs += [d for d in sorted((out / "CEREBELLUM").glob("connectome_*/")) if (d / "nodes.tsv").exists()] \
            if (out / "CEREBELLUM").is_dir() else []
        for d in dirs:
            atlas = d.name.replace("connectome_", "cerebellum-") if d.parent.name == "CEREBELLUM" else d.name
            names = [x.get("name", "") for x in _tsv(d / "nodes.tsv")]
            for x in _tsv(d / "nodal_measures.tsv"):
                nod.append(ids(r) + [atlas, x.pop("name", "")] + [json.dumps(x, separators=(",", ":"))])
            for mf in sorted(d.glob("connectome_*.txt")):
                try:
                    A = np.loadtxt(mf)
                except ValueError:
                    continue
                if A.ndim != 2 or A.shape[0] != A.shape[1]:
                    continue
                nm = names if len(names) == len(A) else [f"node_{j + 1}" for j in range(len(A))]
                w = re.sub(r"[^A-Za-z0-9]+", "", mf.stem[len("connectome_"):])
                aname = re.sub(r"[^A-Za-z0-9]+", "", atlas)
                _write_csv(Path(dest) / "connectomes" / f"{pre}_atlas-{aname}_weight-{w}_connectome.csv",
                           [""] + nm, ([nm[j]] + [float(f"{v:.6g}") for v in A[j]] for j in range(len(A))))
                nmat += 1
    # nodal: expand the measure columns
    mcols = sorted({k for x in nod for k in json.loads(x[-1])})
    written["nodal_measures.csv"] = _write_csv(tab / "nodal_measures.csv",
                                               ["scan", "participant", "session", "atlas", "region_name"] + mcols,
                                               (x[:-1] + [json.loads(x[-1]).get(k) for k in mcols] for x in nod))
    written["connectome matrices (connectomes/)"] = nmat
    # 5. tables of add-ons: one file per table, all scans below each other
    from .addons import results as addon_results
    tabs: dict = {}
    for r in rows:
        for a in addon_results(r["out"]):
            for o in a["outputs"]:
                if o["type"] == "table":
                    try:
                        with open(o["path"], encoding="utf-8-sig", newline="") as f:
                            t = list(csv.DictReader(f, delimiter="\t" if o["path"].endswith(".tsv") else ","))
                    except (OSError, UnicodeDecodeError, csv.Error) as exc:
                        log(f"[WARNING] {r['scan']}: the table {o['file']} of {a['title']} cannot be read ({exc})")
                        continue
                    tabs.setdefault(f"addon_{addon_key(a, o)}.csv", []).extend((ids(r), {str(k): v for k, v in x.items() if k is not None}) for x in t)
    for name, t in tabs.items():
        cs = list(dict.fromkeys(k for _, x in t for k in x))
        written[name] = _write_csv(tab / name, ["scan", "participant", "session"] + cs, (i + [x.get(k) for k in cs] for i, x in t))
    return written


# ----------------------------------------------------------------------------- everything
README = """dmriplat export — {date}, dmriplat {version}
Scans: {n} ({sample} sample of the study workspace {ws}).

FOLDERS
  tables/measures.csv            one row per scan: participant columns and every scalar measure
  tables/measures_dictionary.csv what each column of measures.csv is (family, description)
  tables/tract_profiles.csv      tract profiles, node by node (long format: one row per value)
  tables/regions.csv             mean and median of each map in each atlas region (scan's own space)
  tables/nodal_measures.csv      graph measures of each connectome node
  tables/scans.csv               what was exported for each scan, alignment checks, and why not
  figures/                       one alignment check figure per scan (look at every one)
  connectomes/                   one CSV per connectome matrix, region names as row and column headers
  sub-*/[ses-*/]dwi/             maps in MNI space ({space}, {res} mm): param-<map>_dwimap, brain mask, T1w
  group/                         mean and SD of each map over scans, coverage, template T1 (underlay)

MAPS IN MNI SPACE
  Each scan's maps went from its diffusion grid to the MNI grid in one step: the nonlinear
  T1 -> template warp and the rigid T1 -> diffusion registration that dmriplat computed when the
  scan was processed, trilinear interpolation. Outside the brain mask values are 0 (as FSL
  expects). Diffusivities in mm^2/s; FA, kurtosis and fractions dimensionless.
  Voxel-wise analysis: use group/*_desc-coverage_mask (e.g. threshold 0.9) as the analysis mask,
  and smooth if your method expects it. Look at figures/*_alignment.png for every scan:
  top row, the T1 in MNI with the template's white matter outlined (checks the T1 -> MNI warp);
  bottom row, the FA with the scan's own T1 white matter outlined (checks the T1 -> diffusion
  registration; residual distortion of the diffusion data shows here, along the phase-encoding
  direction). tables/scans.csv gives the same as numbers: fa_t1_wm_correlation (FA against the
  scan's own T1 white matter) and fa_group_correlation (FA against the mean of the other scans);
  a value clearly lower than the other scans' is flagged in the note column.
  Template: ICBM 2009b nonlinear asymmetric, (c) 1993-2004 Louis Collins, McConnell Brain Imaging
  Centre, Montreal Neurological Institute, McGill University (free use with this notice).

TABLES
  Long tables (tract_profiles, regions, nodal_measures) have one row per value: filter by
  'metric' and pivot to wide format if your software needs it (R: tidyr::pivot_wider;
  pandas: DataFrame.pivot_table; SPSS: Data > Restructure). Empty cells: not available.
  regions.csv: region values are read in the scan's own (diffusion) space, at each voxel of the
  atlas placed on the scan's T1, inside the diffusion brain mask; small or thin regions are
  affected by partial volume (fraction_in_dwi_brain_mask tells how much of a region is covered).
"""


def export_study(ws, dest=None, sample: str = "analysis", res: float = 2.0, maps=None, do_maps: bool = True,
                 do_tables: bool = True, log=print) -> dict:
    """Export the study's sample. Returns a summary (also written as export.json)."""
    rows, meta_cols = sample_rows(ws, sample)
    if not rows:
        raise ValueError("no scans in the " + ("analysis sample (Study tab)" if sample == "analysis" else "processed scans"))
    for r in rows:
        r["out"] = str(ws.out_dir(r["scan"]))
    dest = Path(dest) if dest else Path(ws.root) / "export"
    dest.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log(f"exporting {len(rows)} scans to {dest}")
    recs = []
    if do_maps:
        log(f"── maps in MNI space ({SPACE}, {res} mm)")
        recs = export_maps(rows, dest, res, maps, log)
    written = {}
    if do_tables:
        log("── tables")
        written = export_tables(rows, meta_cols, dest, log)
    by = {x["scan"]: x for x in recs}
    kurt = {r["scan"]: kurtosis_repair(r["out"]) for r in rows}
    old = [k for k, v in kurt.items() if v == "not repaired"]
    kurt_note = ""
    if old and "repaired" in kurt.values():
        kurt_note = ("kurtosis (DKI) maps were made in two ways: impossible values were not repaired in " + ", ".join(old)
                     + ". Process these scans again before you compare kurtosis; the other measures are not affected")
        log(f"  [WARNING] {kurt_note}")
    written["scans.csv"] = _write_csv(dest / "tables" / "scans.csv", [
        "scan", "participant", "session", "status", "decision", "has_t1", "maps_route", "maps_written",
        "t1_template_correlation", "fa_group_correlation", "fa_t1_wm_correlation", "alignment_figure", "kurtosis_maps", "note"], (
        [r["scan"], r["participant"], r["session"], r.get("auto_status"), (r.get("decision") or {}).get("decision"),
         r.get("has_t1"), by.get(r["scan"], {}).get("route"), " ".join(by.get(r["scan"], {}).get("maps_written", [])),
         by.get(r["scan"], {}).get("t1_template_correlation"), by.get(r["scan"], {}).get("fa_group_correlation"),
         by.get(r["scan"], {}).get("fa_t1_wm_correlation"), by.get(r["scan"], {}).get("figure"),
         kurt[r["scan"]],
         by.get(r["scan"], {}).get("maps_note", "" if do_maps else "maps not exported")] for r in rows))
    summary = {"dmriplat": _version(), "date": time.strftime("%Y-%m-%d %H:%M"), "sample": sample, "scans": len(rows),
               "space": SPACE, "resolution_mm": res, "maps": bool(do_maps),
               "scans_with_maps": sum(1 for x in recs if x["maps_written"]),
               "skipped_maps": {x["scan"]: x["maps_note"] for x in recs if not x["maps_written"] and x.get("maps_note")},
               "alignment_flags": {x["scan"]: x["maps_note"] for x in recs if x["maps_written"] and x.get("maps_note")},
               "kurtosis_note": kurt_note, "tables": written, "seconds": round(time.time() - t0, 1), "folder": str(dest)}
    (dest / "export.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (dest / "README.txt").write_text(README.format(date=summary["date"], version=_version(), n=len(rows), sample=sample,
                                                   ws=ws.root, space=SPACE, res=res), encoding="utf-8")
    (dest / "dataset_description.json").write_text(json.dumps({
        "Name": "dmriplat derivatives", "BIDSVersion": "1.9.0", "DatasetType": "derivative",
        "GeneratedBy": [{"Name": "dmriplat", "Version": _version()}]}, indent=2) + "\n", encoding="utf-8")
    log(f"done in {summary['seconds']:.0f} s: {summary['scans_with_maps']} scans with maps; tables: "
        + ", ".join(f"{k} ({v})" for k, v in written.items()))
    return summary


def available(ws, sample: str = "analysis") -> dict:
    """What an export of this sample would contain (for the GUI)."""
    rows, meta = sample_rows(ws, sample)
    maps, n_t1 = {}, 0
    for r in rows:
        out = ws.out_dir(r["scan"])
        if t1_route(out) is not None:
            n_t1 += 1
            for k in scan_maps(out):
                if k != "mask":
                    maps[k] = maps.get(k, 0) + 1
    order = list(TENSOR_MAPS)
    return {"sample": sample, "scans": len(rows), "scans_with_t1_warp": n_t1, "metadata_columns": meta,
            "maps": [{"name": k, "n": maps[k]} for k in sorted(maps, key=lambda k: (order.index(k) if k in order else 9, k))],
            "folder": str(Path(ws.root) / "export"), "space": SPACE}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="dmri-export", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("workspace", help="dmriplat workspace folder (the GUI's)")
    ap.add_argument("--out", help="destination folder (default: workspace/export)")
    ap.add_argument("--sample", choices=["analysis", "processed"], default="analysis",
                    help="analysis: the Study tab's analysis sample (default); processed: every processed scan not excluded")
    ap.add_argument("--res", type=float, choices=[1.0, 2.0], default=2.0, help="MNI voxel size in mm (default 2)")
    ap.add_argument("--maps", nargs="+", help="only these maps (e.g. FA MD NODDI_NDI); default all")
    ap.add_argument("--no-maps", action="store_true", help="tables only")
    ap.add_argument("--no-tables", action="store_true", help="maps only")
    a = ap.parse_args(argv)
    from .gui.server import Workspace
    ws = Workspace(Path(a.workspace).expanduser())
    try:
        export_study(ws, a.out, a.sample, a.res, a.maps, not a.no_maps, not a.no_tables)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

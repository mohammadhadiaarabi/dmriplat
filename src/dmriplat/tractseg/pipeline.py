"""TractSeg bundle segmentation from CSD or GQI peaks, in subject space.

Follows TractSeg's published inference (Wasserthal et al. 2018; tractseg/python_api.py,
Apache-2.0), reimplemented without PyTorch or FSL:

1. Rigid (6 dof) alignment of the subject FA to TractSeg's MNI FA template (TractSeg uses
   FSL flirt with mutual information; here dmriplat.register with NMI). The peaks are
   resampled onto an MNI-aligned grid at the subject's voxel size (nearest neighbour, so
   peaks are never averaged) and each vector is rotated by the transform — vectors are in
   the world frame, as MRtrix's sh2peaks writes them and as TractSeg expects.
2. The first three peaks (9 channels, vector × amplitude) are cropped to their bounding box,
   zero-padded to a cube and zoomed to 144³ (nearest neighbour).
3. Every 2D slice along x, y and z is normalised (zero mean, unit variance over the whole
   slice) and segmented; the three orientations' probabilities are averaged and thresholded
   at 0.5. Because of the per-slice normalisation the absolute scale of the peaks (FOD
   amplitude or QA) does not matter.
4. TractSeg's bundle-specific rule for CA and fornix (lower threshold and closing when the
   bundle falls into two large pieces) and its default clean-up (remove blobs ≤ 50 voxels,
   keeping the largest), then back to the MNI grid and, through the inverse transform, to
   the subject's grid.

The network was trained on CSD peaks (and bedpostX peaks) from HCP data. GQI peaks are a
different input; the agreement between the two must be checked on real data (see the
README for the measured Dice).
"""

from __future__ import annotations

from ..accel import gpu_fallback
import json
import time
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

from ..register import nmi, register
from .network import SIZE, TractSegNet, make_net  # noqa: F401  (TractSegNet re-exported)

BUNDLES = ['AF_left', 'AF_right', 'ATR_left', 'ATR_right', 'CA', 'CC_1', 'CC_2', 'CC_3', 'CC_4', 'CC_5', 'CC_6',
           'CC_7', 'CG_left', 'CG_right', 'CST_left', 'CST_right', 'MLF_left', 'MLF_right', 'FPT_left',
           'FPT_right', 'FX_left', 'FX_right', 'ICP_left', 'ICP_right', 'IFO_left', 'IFO_right', 'ILF_left',
           'ILF_right', 'MCP', 'OR_left', 'OR_right', 'POPT_left', 'POPT_right', 'SCP_left', 'SCP_right',
           'SLF_I_left', 'SLF_I_right', 'SLF_II_left', 'SLF_II_right', 'SLF_III_left', 'SLF_III_right',
           'STR_left', 'STR_right', 'UF_left', 'UF_right', 'CC', 'T_PREF_left', 'T_PREF_right', 'T_PREM_left',
           'T_PREM_right', 'T_PREC_left', 'T_PREC_right', 'T_POSTC_left', 'T_POSTC_right', 'T_PAR_left',
           'T_PAR_right', 'T_OCC_left', 'T_OCC_right', 'ST_FO_left', 'ST_FO_right', 'ST_PREF_left',
           'ST_PREF_right', 'ST_PREM_left', 'ST_PREM_right', 'ST_PREC_left', 'ST_PREC_right', 'ST_POSTC_left',
           'ST_POSTC_right', 'ST_PAR_left', 'ST_PAR_right', 'ST_OCC_left', 'ST_OCC_right']
SPECIAL = {"CA": (0.3, 200), "FX_left": (0.4, 100), "FX_right": (0.4, 100)}  # threshold, big-blob size


# ----------------------------------------------------------------------------- geometry
def mni_grid(template_affine: np.ndarray, template_shape, spacing: float):
    """MNI-aligned grid covering the template's field of view at ``spacing`` mm."""
    t_sp = np.abs(np.diag(template_affine)[:3])
    shape = tuple(int(np.floor(n * s / spacing)) for n, s in zip(template_shape, t_sp))
    aff = template_affine.copy()
    aff[:3, :3] = np.diag(np.sign(np.diag(template_affine)[:3]) * spacing)
    return shape, aff


def peaks_to_grid(vec: np.ndarray, src_affine: np.ndarray, dst_shape, dst_affine: np.ndarray,
                  transform: np.ndarray) -> np.ndarray:
    """Resample peak vectors (X,Y,Z,K,3, world frame) onto a destination grid.

    ``transform`` maps destination world points to source world points (rigid). Nearest
    neighbour, and each vector is rotated into the destination frame (Rᵀ v)."""
    ijk = np.indices(dst_shape).reshape(3, -1).T.astype(float)
    world = ijk @ dst_affine[:3, :3].T + dst_affine[:3, 3]
    src_world = world @ transform[:3, :3].T + transform[:3, 3]
    src_vox = np.rint((src_world - src_affine[:3, 3]) @ np.linalg.inv(src_affine[:3, :3]).T).astype(int)
    inside = np.all((src_vox >= 0) & (src_vox < np.array(vec.shape[:3])), 1)
    out = np.zeros((len(ijk),) + vec.shape[3:], np.float32)
    v = np.nan_to_num(vec[tuple(src_vox[inside].T)])
    out[inside] = v @ transform[:3, :3]  # (Rᵀ v)ᵀ = vᵀ R
    return out.reshape(tuple(dst_shape) + vec.shape[3:])


def labels_to_grid(lab: np.ndarray, src_affine: np.ndarray, dst_shape, dst_affine: np.ndarray,
                   transform: np.ndarray) -> np.ndarray:
    """Nearest-neighbour resampling of a (X,Y,Z,C) label image; transform: dst world → src world."""
    m = np.linalg.inv(src_affine) @ transform @ dst_affine
    out = np.zeros(tuple(dst_shape) + lab.shape[3:], lab.dtype)
    for c in range(lab.shape[3]):
        out[..., c] = ndimage.affine_transform(lab[..., c], m[:3, :3], m[:3, 3], output_shape=dst_shape,
                                               order=0, cval=0)
    return out


# ----------------------------------------------------------------------------- TractSeg steps
def crop_pad_zoom(data: np.ndarray):
    nz = np.argwhere(np.any(data != 0, axis=-1))
    lo, hi = nz.min(0), nz.max(0) + 1
    crop = data[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    big = max(crop.shape[:3])
    pads = [(big - n) / 2 for n in crop.shape[:3]]
    cube = np.zeros((big, big, big, data.shape[3]), np.float32)
    cube[int(pads[0]):int(pads[0]) + crop.shape[0], int(pads[1]):int(pads[1]) + crop.shape[1],
         int(pads[2]):int(pads[2]) + crop.shape[2]] = crop
    zoom = SIZE / big
    out = np.stack([ndimage.zoom(cube[..., c], zoom, order=0) for c in range(cube.shape[3])], -1)
    return out, {"lo": lo, "hi": hi, "pads": pads, "zoom": zoom, "shape": data.shape[:3]}


def undo_crop_pad_zoom(seg: np.ndarray, t: dict) -> np.ndarray:
    back = np.stack([ndimage.zoom(seg[..., c], 1 / t["zoom"], order=0) for c in range(seg.shape[3])], -1)
    sl = []
    for ax in range(3):
        p = t["pads"][ax]
        resid = 1 if p - int(p) == 0.5 else 0
        sl.append(slice(int(p), back.shape[ax] - int(p) - resid))
    back = back[tuple(sl)]
    full = np.zeros(tuple(t["shape"]) + (seg.shape[3],), seg.dtype)
    lo = t["lo"]
    n = [min(back.shape[i], t["hi"][i] - lo[i]) for i in range(3)]
    full[lo[0]:lo[0] + n[0], lo[1]:lo[1] + n[1], lo[2]:lo[2] + n[2]] = back[:n[0], :n[1], :n[2]]
    return full


def predict_probabilities(net, data: np.ndarray, batch: int = 8, orientations=(0, 1, 2), log=lambda m: None):
    """data (144,144,144,9) → mean probability over orientations (144,144,144,n_classes)."""
    acc = None
    for ax in orientations:
        t = time.time()
        for s in range(0, SIZE, batch):
            idx = list(range(s, min(s + batch, SIZE)))
            if ax == 0:
                x = data[idx].transpose(0, 3, 1, 2)
            elif ax == 1:
                x = data[:, idx].transpose(1, 3, 0, 2)
            else:
                x = data[:, :, idx].transpose(2, 3, 0, 1)
            x = x.astype(np.float32)
            mean = x.mean(axis=(1, 2, 3), keepdims=True)
            std = x.std(axis=(1, 2, 3), keepdims=True) + 1e-8
            y = net((x - mean) / std).transpose(0, 2, 3, 1)  # (bs, a, b, classes)
            if acc is None:
                acc = np.zeros((SIZE, SIZE, SIZE, y.shape[-1]), np.float32)
            if ax == 0:
                acc[idx] += y
            elif ax == 1:
                acc[:, idx] += y.transpose(1, 0, 2, 3)
            else:
                acc[:, :, idx] += y.transpose(1, 2, 0, 3)
        log(f"  orientation {'xyz'[ax]}: {time.time() - t:.0f} s")
    acc /= len(orientations)   # in place: a copy would add 860 MB
    return acc


def binarise(probs: np.ndarray, bundles=BUNDLES, threshold: float = 0.5, special: bool = True) -> np.ndarray:
    out = np.zeros(probs.shape, np.uint8)
    for i, b in enumerate(bundles):
        p = probs[..., i]
        if special and b in SPECIAL:
            thr, big = SPECIAL[b]
            lab, _ = ndimage.label(p > threshold)
            counts = np.sort(np.bincount(lab.ravel())[1:])[::-1]
            if (counts > big).sum() >= 2:  # bundle broke into two large pieces
                out[..., i] = ndimage.binary_closing(p > thr, structure=np.ones((6, 6, 6)))
                continue
        out[..., i] = p > threshold
    return out


def remove_small_blobs(seg: np.ndarray, max_size: int = 50) -> np.ndarray:
    out = seg.copy()
    for c in range(seg.shape[3]):
        lab, n = ndimage.label(seg[..., c])
        if n <= 1:
            continue
        counts = np.bincount(lab.ravel())
        counts[0] = 0
        keep = counts > max_size
        keep[np.argmax(counts)] = True
        keep[0] = False
        out[..., c] = keep[lab]
    return out


# ----------------------------------------------------------------------------- workflow
@dataclass
class TractSegResult:
    segmentation: np.ndarray        # (X,Y,Z,72) subject space, uint8
    probabilities_mni: np.ndarray | None
    to_mni: np.ndarray              # MNI world → subject world (4×4)
    report: dict


def fod_to_peaks(fod: np.ndarray, n_peaks: int = 3) -> np.ndarray:
    """Peaks of WM FODs as TractSeg's training data had them (MRtrix sh2peaks defaults: the
    three largest maxima, no amplitude threshold), x,y,z × amplitude, world frame."""
    from ..models.csd import find_peaks
    from ..models.sh import lmax_from_n
    lmax = lmax_from_n(fod.shape[-1])
    m = np.any(fod != 0, axis=-1)
    v, a = find_peaks(fod[m], lmax, n_peaks=n_peaks, rel_threshold=0.0, abs_threshold=0.0)
    out = np.full(fod.shape[:3] + (3 * n_peaks,), np.nan, np.float32)
    out[m] = (v * a[..., None]).reshape(-1, 3 * n_peaks)
    return out


@gpu_fallback
def run_tractseg(peaks_path, fa_path, out_dir, *, models_directory=None, single_orientation: bool = False,
                 keep_probabilities: bool = False, postprocess: bool = True, net=None, fod: bool = False,
                 log=print) -> TractSegResult:
    """``peaks_path``: peaks image (vectors × amplitude), or with ``fod=True`` a WM FOD (SH)
    image from which unthresholded peaks are taken (recommended for CSD: matches training)."""
    from .models import model_paths
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    pk_img = nib.load(str(peaks_path))
    pk = np.asarray(pk_img.dataobj, np.float32)
    if fod:
        pk = fod_to_peaks(pk)
    k = pk.shape[-1] // 3
    vec = pk.reshape(pk.shape[:3] + (k, 3))
    # strongest three peaks per voxel (GQI may store five)
    amp = np.linalg.norm(np.nan_to_num(vec), axis=-1)
    order = np.argsort(-amp, axis=-1)[..., :3]
    vec = np.take_along_axis(np.nan_to_num(vec), order[..., None], axis=-2)
    if vec.shape[-2] < 3:
        vec = np.concatenate([vec, np.zeros(vec.shape[:3] + (3 - vec.shape[-2], 3), vec.dtype)], -2)
    fa_img = nib.load(str(fa_path))
    fa = np.nan_to_num(np.asarray(fa_img.dataobj, np.float32))
    if net is None:
        paths = model_paths(models_directory)
        net = make_net(paths["onnx"])
        template_path = paths["template"]
    else:
        from .models import models_dir
        template_path = Path(models_directory or models_dir()) / "MNI_FA_template.nii.gz"
    tpl_img = nib.load(str(template_path))
    tpl = np.asarray(tpl_img.dataobj, np.float32)

    log("── TractSeg: rigid alignment of FA to the MNI FA template")
    reg = register(tpl, tpl_img.affine, fa, pk_img.affine, dof=6, fixed_mask=tpl > 0, metric=nmi)
    T = reg.matrix  # MNI world → subject world
    spacing = float(np.sqrt((pk_img.affine[:3, :3] ** 2).sum(0)).min())
    gshape, gaff = mni_grid(tpl_img.affine, tpl.shape, spacing)
    mni_vec = peaks_to_grid(vec, pk_img.affine, gshape, gaff, T)
    data = mni_vec.reshape(gshape + (9,))
    fa_mni = labels_to_grid(fa[..., None], fa_img.affine, gshape, gaff, T)[..., 0]
    tpl_on_grid = labels_to_grid(tpl[..., None], tpl_img.affine, gshape, gaff, np.eye(4))[..., 0]
    agree = float(np.corrcoef(fa_mni[tpl_on_grid > 0], tpl_on_grid[tpl_on_grid > 0])[0, 1])

    cube, tf = crop_pad_zoom(data)
    log("── TractSeg: segmenting 72 bundles")
    probs = predict_probabilities(net, cube, orientations=(0,) if single_orientation else (0, 1, 2), log=log)
    seg = binarise(probs)
    del cube
    if not keep_probabilities:
        probs = None   # free the (144,144,144,72) float32 array before resampling
    seg_mni = undo_crop_pad_zoom(seg, tf)
    if postprocess:
        seg_mni = remove_small_blobs(seg_mni)
    seg_subj = labels_to_grid(seg_mni, gaff, fa.shape, pk_img.affine, np.linalg.inv(T))

    bdir = out / "bundle_segmentations"
    bdir.mkdir(exist_ok=True)
    vox_ml = float(np.abs(np.linalg.det(pk_img.affine[:3, :3]))) / 1000
    volumes = {}
    for i, b in enumerate(BUNDLES):
        nib.save(nib.Nifti1Image(seg_subj[..., i].astype(np.uint8), pk_img.affine), str(bdir / f"{b}.nii.gz"))
        volumes[b] = round(float(seg_subj[..., i].sum()) * vox_ml, 2)
    nib.save(nib.Nifti1Image(seg_subj.astype(np.uint8), pk_img.affine), str(out / "bundle_segmentations.nii.gz"))
    nib.save(nib.Nifti1Image(seg_mni.astype(np.uint8), gaff), str(out / "bundle_segmentations_MNI.nii.gz"))
    np.savetxt(out / "subject_to_MNI_world.txt", np.linalg.inv(T), fmt="%.8f",
               header="4x4 world (RAS mm) transform: subject point -> MNI point")
    report = {"method": "TractSeg (Wasserthal 2018), 72 bundles, ONNX", "peaks": str(peaks_path),
              "input": "WM FOD → unthresholded peaks" if fod else "peaks image",
              "registration": {"metric": "nmi", "dof": 6, "fa_template_correlation": round(agree, 3)},
              "orientations": 1 if single_orientation else 3, "postprocess": postprocess,
              "empty_bundles": [b for b in BUNDLES if volumes[b] == 0],
              "bundle_volumes_ml": volumes, "seconds": round(time.time() - t0, 1)}
    (out / "tractseg.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (out / "bundle_names.txt").write_text("\n".join(BUNDLES) + "\n", encoding="utf-8")
    return TractSegResult(segmentation=seg_subj, probabilities_mni=probs,
                          to_mni=T, report=report)


def main(argv=None) -> int:
    import argparse
    p = argparse.ArgumentParser(
        prog="dmri-tractseg",
        description="TractSeg bundle segmentation (72 bundles) from dmri-fod (CSD) or dmri-gqi peaks, "
                    "in subject space. Needs: dmri-models install tractseg.")
    p.add_argument("peaks", help="*_gqi_peaks.nii.gz (dmri-gqi), *_peaks.nii.gz, or with --fod a *_wmfod.nii.gz")
    p.add_argument("--fod", action="store_true",
                   help="input is a WM FOD (dmri-fod *_wmfod.nii.gz): peaks taken without threshold, as "
                        "MRtrix sh2peaks gave TractSeg's training data (recommended for CSD)")
    p.add_argument("--fa", required=True, help="FA map of the same subject (e.g. dmri-tensor *_FA.nii.gz)")
    p.add_argument("-o", "--out", required=True)
    p.add_argument("--models-dir")
    p.add_argument("--single-orientation", action="store_true", help="x slices only (3× faster)")
    p.add_argument("--no-postprocess", action="store_true")
    a = p.parse_args(argv)
    try:
        r = run_tractseg(a.peaks, a.fa, a.out, models_directory=Path(a.models_dir) if a.models_dir else None,
                         single_orientation=a.single_orientation, postprocess=not a.no_postprocess,
                         fod=a.fod)
    except FileNotFoundError as exc:
        print(f"error: {exc}")
        return 2
    print(json.dumps({k: v for k, v in r.report.items() if k != "bundle_volumes_ml"}, indent=2))
    return 0

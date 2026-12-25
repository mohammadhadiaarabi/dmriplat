"""Brain regions from the diffusion scan itself, without a T1 (SynthSeg).

SynthSeg (Billot et al., Medical Image Analysis 2023;86:102789) is a network trained on images
of random contrast and resolution, so it can label a b = 0 image. dmriplat runs the SynthSeg 2.0
segmentation network with ONNX Runtime (macOS, Windows, Linux; no graphics card needed) on the
mean b = 0 image and reads the average of each diffusion measure in 32 brain regions.

How far to trust it. On ds001226 CON01 and CON03, labels from the 2.5 mm b0 were compared with
SynthSeg's own labels from the T1. Overlap (Dice): thalamus 0.88-0.89, white matter 0.84-0.85,
caudate and putamen 0.83-0.84, hippocampus 0.74-0.75, cortex 0.69-0.70. Volumes were biased
(ventricles about 25 % too large, hippocampus 17 % too small): use the regions to average
measures, not as volumes. With a T1, the T1 parcellation is the better choice.

The weights are the original ones (FreeSurfer Software License, MGH; research use, clinical use
not advised) in the safetensors conversion of MedMLX/synthseg-mlx. ``dmri-models install
synthseg`` downloads them (53 MB), checks them and converts them on this computer. This module's
own code is written from the network description; no SynthSeg code is included.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
from scipy import ndimage

REVISION = "3853dafdd87536ed0f59ecaee03df0f865274c21"
URL = f"https://huggingface.co/MedMLX/synthseg-mlx/resolve/{REVISION}/"
WEIGHTS, SHA256 = "synthseg_2.0.safetensors", "587e746039251b94431491b4ed6a5596dff90eebe6fc450ad4f3b081350a018b"
LICENCE = "LICENSE-FREESURFER.txt"
NEEDS_GB = 4.0

# FreeSurfer label values in the order of the network's 33 output channels
REGIONS = {
    2: "Left-Cerebral-White-Matter", 3: "Left-Cerebral-Cortex", 4: "Left-Lateral-Ventricle",
    5: "Left-Inf-Lat-Vent", 7: "Left-Cerebellum-White-Matter", 8: "Left-Cerebellum-Cortex",
    10: "Left-Thalamus", 11: "Left-Caudate", 12: "Left-Putamen", 13: "Left-Pallidum",
    14: "3rd-Ventricle", 15: "4th-Ventricle", 16: "Brain-Stem", 17: "Left-Hippocampus",
    18: "Left-Amygdala", 24: "CSF", 26: "Left-Accumbens-area", 28: "Left-VentralDC",
    41: "Right-Cerebral-White-Matter", 42: "Right-Cerebral-Cortex", 43: "Right-Lateral-Ventricle",
    44: "Right-Inf-Lat-Vent", 46: "Right-Cerebellum-White-Matter", 47: "Right-Cerebellum-Cortex",
    49: "Right-Thalamus", 50: "Right-Caudate", 51: "Right-Putamen", 52: "Right-Pallidum",
    53: "Right-Hippocampus", 54: "Right-Amygdala", 58: "Right-Accumbens-area", 60: "Right-VentralDC"}
LABELS = np.array([0, *REGIONS], np.int16)
FLUID = {4, 5, 14, 15, 24, 43, 44}
MIN_VOXELS = 10          # smaller regions on the diffusion grid give no average


# ----------------------------------------------------------------------------- model
def model_dir() -> Path:
    return Path(os.environ.get("DMRIPLAT_MODELS", Path.home() / ".dmriplat" / "models")) / "synthseg"


def model_path() -> Path:
    return model_dir() / "synthseg_2.0.onnx"


def installed() -> bool:
    import importlib.util
    return model_path().exists() and importlib.util.find_spec("onnxruntime") is not None


def read_safetensors(path) -> dict:
    raw = Path(path).read_bytes()
    n = struct.unpack("<Q", raw[:8])[0]
    out = {}
    for k, v in json.loads(raw[8:8 + n]).items():
        if k != "__metadata__":
            if v["dtype"] != "F32":
                raise ValueError(f"{k}: unexpected type {v['dtype']}")
            a, b = v["data_offsets"]
            out[k] = np.frombuffer(raw[8 + n + a:8 + n + b], "<f4").reshape(v["shape"])
    return out


def build_onnx(w: dict, dest) -> None:
    """The five-level 3D U-Net (two 3×3×3 convolutions + ELU per level, then batch normalisation;
    the skip connection is taken before the normalisation) as an ONNX graph."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    nodes, init = [], []

    def const(name, a):
        init.append(numpy_helper.from_array(np.ascontiguousarray(a), name))
        return name

    def conv(x, name, elu=True):
        k = np.moveaxis(w[name + ".weight"], -1, 1)              # (out, x, y, z, in) → (out, in, x, y, z)
        pad = [k.shape[2] // 2] * 6
        nodes.append(helper.make_node("Conv", [x, const(name + ".w", k), const(name + ".b", w[name + ".bias"])],
                                      [name + "_c"], pads=pad))
        if not elu:
            return name + "_c"
        nodes.append(helper.make_node("Elu", [name + "_c"], [name + "_o"], alpha=1.0))
        return name + "_o"

    def norm(x, name):
        p = [const(f"{name}.{k}", w[f"{name}.{k}"]) for k in ("weight", "bias", "running_mean", "running_var")]
        nodes.append(helper.make_node("BatchNormalization", [x, *p], [name + "_o"], epsilon=1e-3))
        return name + "_o"
    scales = const("scales", np.array([1, 1, 2, 2, 2], np.float32))
    x, skips = "image", []
    for i in range(5):
        x = conv(conv(x, f"unet_conv_downarm_{i}_0"), f"unet_conv_downarm_{i}_1")
        skips.append(x)
        x = norm(x, f"unet_bn_down_{i}")
        if i < 4:
            nodes.append(helper.make_node("MaxPool", [x], [f"pool{i}"], kernel_shape=[2, 2, 2], strides=[2, 2, 2]))
            x = f"pool{i}"
    for i in range(4):
        nodes.append(helper.make_node("Resize", [x, "", scales], [f"up{i}"], mode="nearest",
                                      coordinate_transformation_mode="asymmetric", nearest_mode="floor"))
        nodes.append(helper.make_node("Concat", [skips[3 - i], f"up{i}"], [f"cat{i}"], axis=1))
        x = conv(conv(f"cat{i}", f"unet_conv_uparm_{5 + i}_0"), f"unet_conv_uparm_{5 + i}_1")
        x = norm(x, f"unet_bn_up_{i}")
    x = conv(x, "unet_likelihood", elu=False)
    nodes.append(helper.make_node("ArgMax", [x], ["label"], axis=1, keepdims=0))
    g = helper.make_graph(nodes, "synthseg", [helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 1, "x", "y", "z"])],
                          [helper.make_tensor_value_info("label", TensorProto.INT64, [1, "x", "y", "z"])], init)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)],
                          doc_string="SynthSeg 2.0 segmentation network, converted by dmriplat (a modified form of the "
                                     "original). FreeSurfer Software License, see " + LICENCE)
    m.ir_version = 9
    onnx.checker.check_model(m)
    tmp = Path(dest).with_suffix(".tmp")
    onnx.save(m, str(tmp))
    os.replace(tmp, dest)


def install(source=None, log=print) -> Path:
    """``source``: a downloaded synthseg_2.0.safetensors (otherwise it is downloaded)."""
    import importlib.util
    missing = [m for m in ("onnx", "onnxruntime") if importlib.util.find_spec(m) is None]
    if missing:
        import subprocess
        from ._subproc import NO_WINDOW
        subprocess.run([sys.executable, "-m", "pip", "install", "onnx>=1.14", "onnxruntime>=1.16"], check=True, **NO_WINDOW)
        importlib.invalidate_caches()
    d = model_dir()
    d.mkdir(parents=True, exist_ok=True)

    def get(name):
        req = urllib.request.Request(URL + name, headers={"User-Agent": "dmriplat"})
        with urllib.request.urlopen(req, timeout=600) as r:
            return r.read()
    if source:
        f, temporary = Path(source), False
    else:
        log("downloading the SynthSeg 2.0 weights (53 MB)")
        f, temporary = d / WEIGHTS, True
        f.write_bytes(get(WEIGHTS))
    try:
        if hashlib.sha256(f.read_bytes()).hexdigest() != SHA256:
            raise ValueError("the SynthSeg weights are not the expected file (damaged or changed download); nothing was installed")
        (d / LICENCE).write_bytes(get(LICENCE))
        build_onnx(read_safetensors(f), model_path())
    finally:
        if temporary:
            f.unlink(missing_ok=True)
    (d / "NOTICE.txt").write_text(
        "SynthSeg 2.0 segmentation weights: Billot et al., Medical Image Analysis 2023;86:102789; FreeSurfer Software "
        f"License (see {LICENCE}): research use; clinical applications are neither recommended nor advised.\n"
        f"Source: {URL}{WEIGHTS}\nModified: converted to ONNX by dmriplat, values unchanged.\n", encoding="utf-8")
    log("SynthSeg installed (FreeSurfer Software License: for research, not for clinical use)")
    return d


# ----------------------------------------------------------------------------- segmentation
def segment(image: np.ndarray, affine: np.ndarray, mask: np.ndarray | None = None, log=print):
    """FreeSurfer label values on a 1 mm grid along the world axes, and that grid's affine."""
    if not installed():
        raise RuntimeError("SynthSeg is not installed (Models tab, or: dmri-models install synthseg)")
    import onnxruntime as ort
    from .accel import n_workers
    try:
        import psutil
        free = psutil.virtual_memory().available / 1e9
        if free < NEEDS_GB:
            log(f"  [NOTE] SynthSeg needs up to {NEEDS_GB} GB of memory and {free:.1f} GB are free: it may be slow; "
                "close other programs if it fails")
    except ImportError:
        pass
    img = np.nan_to_num(np.asarray(image, np.float32))
    if mask is not None:
        img = img * ndimage.binary_dilation(mask, iterations=1)
    ijk = np.argwhere(mask if mask is not None else img > 0)
    if len(ijk) < 1000:
        raise ValueError("no brain found in the image")
    w = ijk @ affine[:3, :3].T + affine[:3, 3]
    lo, hi = np.floor(w.min(0)) - 8, np.ceil(w.max(0)) + 8
    n = (np.ceil((hi - lo + 1) / 32) * 32).astype(int)             # the network halves the grid 4 times
    lo = np.round((lo + hi) / 2 - n / 2)
    A = np.eye(4)
    A[:3, 3] = lo
    M = np.linalg.inv(affine) @ A
    x = ndimage.affine_transform(img, M[:3, :3], M[:3, 3], output_shape=tuple(n), order=1)
    a, b = np.percentile(x, [0.5, 99.5])
    x = np.clip((x - a) / max(b - a, 1e-6), 0, 1).astype(np.float32)
    so = ort.SessionOptions()
    so.intra_op_num_threads = n_workers()
    so.enable_cpu_mem_arena = False
    so.log_severity_level = 3
    t0 = time.time()
    s = ort.InferenceSession(str(model_path()), so, providers=["CPUExecutionProvider"])
    lab = LABELS[s.run(None, {"image": x[None, None]})[0][0]]
    del s
    c, k = ndimage.label(lab > 0)
    if k > 1:                                                      # islands outside the brain
        lab[c != np.argmax(np.bincount(c.ravel())[1:]) + 1] = 0
    log(f"  SynthSeg: {time.time() - t0:.0f} s")
    return lab, A


def check(lab: np.ndarray, affine: np.ndarray) -> list[str]:
    warn = []
    vox = abs(np.linalg.det(affine[:3, :3])) / 1000
    if not (lab > 0).any():
        return ["SynthSeg found no brain in the b0 image"]
    x = [np.argwhere(lab == v)[:, 0].mean() * affine[0, 0] + affine[0, 3] if (lab == v).any() else None for v in (2, 41)]
    if None not in x and x[0] > x[1]:
        warn.append("SynthSeg's left hemisphere lies to the right of its right hemisphere: the scan's left-right "
                    "orientation may be wrong")
    ml = float((lab > 0).sum() * vox)
    if not 700 < ml < 2200:
        warn.append(f"SynthSeg's brain volume {ml:.0f} ml is implausible: check the figure before using the regions")
    miss = [n for v, n in REGIONS.items() if v not in FLUID and not (lab == v).any()]
    if miss:
        warn.append(f"SynthSeg did not find {', '.join(miss)}")
    return warn


def on_grid(lab: np.ndarray, lab_affine: np.ndarray, shape, affine: np.ndarray) -> np.ndarray:
    """Labels on the diffusion grid: the most frequent of 27 sample points in each voxel."""
    ijk = np.indices(shape).reshape(3, -1).T
    M = np.linalg.inv(lab_affine) @ affine
    votes = np.zeros((len(LABELS), len(ijk)), np.uint8)
    pos = np.searchsorted(LABELS, lab)
    row = np.arange(len(ijk))
    for d in np.stack(np.meshgrid(*[(-1 / 3, 0, 1 / 3)] * 3), -1).reshape(-1, 3):
        v = np.rint((ijk + d) @ M[:3, :3].T + M[:3, 3]).astype(int)
        ok = ((v >= 0) & (v < np.array(lab.shape))).all(1)
        votes[pos[tuple(v[ok].T)], row[ok]] += 1
    return LABELS[votes.argmax(0)].reshape(shape)


# ----------------------------------------------------------------------------- one scan
def run_regions(b0: np.ndarray, affine: np.ndarray, mask: np.ndarray, maps: dict, out_dir, log=print) -> dict:
    """REGIONS/: labels (1 mm and on the diffusion grid), regions.tsv (mean, median and SD of each
    measure per region), a figure and regions.json. ``maps``: {"FA": path, …} on the diffusion grid."""
    import nibabel as nib
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    log("── brain regions from the b0 image (SynthSeg, no T1 needed)")
    lab, A = segment(b0, affine, mask, log=log)
    warn = check(lab, A)
    for w in warn:
        log(f"[WARNING] {w}")
    small = np.where(mask, on_grid(lab, A, mask.shape, affine), 0).astype(np.int16)
    nib.save(nib.Nifti1Image(lab, A), str(out / "regions_1mm.nii.gz"))
    nib.save(nib.Nifti1Image(small, affine), str(out / "regions_space-dwi.nii.gz"))
    vals = {}
    for k, p in maps.items():
        v = np.asarray(nib.load(str(p)).dataobj, np.float32)
        v = v[..., 0] if v.ndim == 4 else v
        if v.shape == mask.shape:
            vals[k] = v
    rows = []
    for v, name in REGIONS.items():
        m = small == v
        r = {"label": v, "region": name, "voxels": int(m.sum()), "approx_volume_ml": round(float((lab == v).sum()) / 1000, 2)}
        for k, x in vals.items():
            y = x[m]
            y = y[np.isfinite(y)]
            ok = len(y) >= MIN_VOXELS
            for s, f in (("mean", np.mean), ("median", np.median), ("sd", np.std)):
                r[f"{s}_{k}"] = f"{float(f(y)):.6g}" if ok else ""
        rows.append(r)
    with open(out / "regions.tsv", "w", encoding="utf-8", newline="") as f:
        f.write("\t".join(rows[0]) + "\n")
        for r in rows:
            f.write("\t".join(str(x) for x in r.values()) + "\n")
    _figure(b0, affine, small, out / "regions.png")
    rep = {"method": "SynthSeg 2.0 on the mean b0 (no T1)", "labels": "FreeSurfer label values", "measures": list(vals), "min_voxels": MIN_VOXELS,
           "regions": len(rows), "with_values": sum(r["voxels"] >= MIN_VOXELS for r in rows), "warnings": warn,
           "note": "Volumes from a b0 image are biased (in two people: ventricles about 25 % too large, hippocampus 17 % too "
                   "small); use the regions to average measures. Research use only."}
    (out / "regions.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    from .provenance import write_provenance
    write_provenance(out / "regions_space-dwi.nii.gz", "regions.synthseg", [], {"weights_sha256": SHA256}, ["synthseg"])
    log(f"  {rep['with_values']} of {rep['regions']} regions large enough for an average ({', '.join(vals)})")
    return rep


COLOURS = {2: "#F2C14E", 3: "#C8553D", 4: "#4F9DDE", 7: "#F7D9A0", 8: "#F49AC1", 10: "#2E7D32", 11: "#8E5BB5",
           12: "#6A3D9A", 13: "#B39DDB", 16: "#8D6E63", 17: "#00A6A6", 18: "#80CBC4", 26: "#AD1457", 28: "#A1887F"}
_SAME = {41: 2, 42: 3, 43: 4, 44: 4, 5: 4, 14: 4, 15: 4, 24: 4, 46: 7, 47: 8, 49: 10, 50: 11, 51: 12, 52: 13, 53: 17, 54: 18,
         58: 26, 60: 28}


def _figure(b0, affine, lab, png) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import nibabel as nib
    from matplotlib.colors import to_rgb
    ras = nib.orientations.io_orientation(affine)
    b0, lab = (nib.orientations.apply_orientation(x, ras) for x in (b0, lab))
    vs = np.sqrt((affine[:3, :3] ** 2).sum(0))[np.argsort(ras[:, 0])]
    rgb = np.zeros(lab.shape + (3,))
    for v in REGIONS:
        rgb[lab == v] = to_rgb(COLOURS[_SAME.get(v, v)])
    c = np.argwhere(np.isin(lab, [10, 49]))
    c = (c if len(c) else np.argwhere(lab > 0)).mean(0).round().astype(int)
    box = [slice(max(0, k.min() - 4), k.max() + 5) for k in np.nonzero(lab > 0)]       # the brain, with a margin
    c = c - [k.start for k in box]
    b0, lab, rgb = b0[tuple(box)], lab[tuple(box)], rgb[tuple(box)]
    g = np.clip(b0 / max(np.percentile(b0[lab > 0], 98), 1e-6), 0, 1)
    fig, ax = plt.subplots(2, 3, figsize=(9, 6), facecolor="black")
    for j, (cut, asp) in enumerate(((lambda v: v[:, :, c[2]], vs[1] / vs[0]), (lambda v: v[:, c[1]], vs[2] / vs[0]),
                                    (lambda v: v[c[0] + 8 if c[0] + 8 < v.shape[0] else c[0]], vs[2] / vs[1]))):
        for i in range(2):
            a = ax[i, j]
            s, k = cut(g), cut(lab) > 0
            im = np.repeat(s[..., None], 3, -1)
            if i:
                im[k] = 0.35 * im[k] + 0.65 * cut(rgb)[k]
            a.imshow(np.swapaxes(im, 0, 1), origin="lower", aspect=asp, interpolation="nearest")
            a.axis("off")
        if j < 2:
            ax[0, j].text(0.02, 0.5, "L", color="w", transform=ax[0, j].transAxes, fontsize=9)
    fig.subplots_adjust(0, 0, 1, 1, 0.02, 0.02)
    fig.savefig(png, dpi=110, facecolor="black")
    plt.close(fig)


def scan_inputs(out_dir, preprocessed, mask):
    """(mean b0, affine, mask, maps) of a processed scan."""
    import nibabel as nib
    from .tractometry import find_maps
    out, img = Path(out_dir), nib.load(str(preprocessed))
    bv = np.loadtxt(str(preprocessed).replace(".nii.gz", ".bval")).ravel()
    b0 = np.asarray(img.dataobj, np.float32)[..., bv < 50].mean(-1)
    return b0, img.affine, np.asarray(nib.load(str(mask)).dataobj) > 0, find_maps([out / "TENSOR", out / "MICRO"])


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="dmri-regions", description="Brain regions of a processed scan from its b0 image, "
                                "without a T1 (SynthSeg; dmri-models install synthseg).")
    p.add_argument("scan", help="the scan's output folder (with pipeline.json)")
    a = p.parse_args(argv)
    out = Path(a.scan)
    try:
        pj = json.loads((out / "pipeline.json").read_text(encoding="utf-8"))
        from .export import _resolve
        pre = _resolve(pj["preprocessed"], out, "PREPROCESSED")
        mask = _resolve(pj["steps"]["tensor"]["mask"], out, "TENSOR")
        if pre is None or mask is None:
            raise ValueError("the scan's preprocessed series or its mask is missing")
        run_regions(*scan_inputs(out, pre, mask), out / "REGIONS")
    except (OSError, KeyError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"written: {out / 'REGIONS'}")
    return 0

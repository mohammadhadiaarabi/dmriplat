"""Command-line preprocessing steps: dmri-denoise, dmri-degibbs."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

from .gradcheck import brain_mask
from .image import load_nifti, save_like
from .preproc import degibbs, mppca
from .provenance import write_provenance
from .sidecar import find_sidecar


def _progress(label: str):
    t0 = time.time()

    def report(done, total):
        if sys.stderr.isatty() or done == total:
            pct = 100 * done / total
            sys.stderr.write(f"\r{label}: {pct:5.1f}%  ({time.time() - t0:.0f} s)")
            if done == total:
                sys.stderr.write("\n")
            sys.stderr.flush()
    return report


def _load_mask(path, image):
    m = load_nifti(path)
    if m.shape[:3] != image.shape[:3] or not np.allclose(m.affine, image.affine, atol=1e-3):
        raise ValueError("mask does not share the image's voxel grid")
    return m.get_volume(0) > 0


# ----------------------------------------------------------------------------- denoise
def denoise_main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="dmri-denoise",
        description="MP-PCA denoising (Veraart et al. 2016; Cordero-Grande et al. 2019). Run this "
                    "first, on the unprocessed series, before Gibbs removal or any correction "
                    "that interpolates the data.")
    p.add_argument("input", help="4D diffusion series (.nii/.nii.gz)")
    p.add_argument("output", help="denoised series")
    p.add_argument("--noise", help="also write the noise map (sigma) here")
    p.add_argument("--residual", help="also write residuals (input − output) here, for QA")
    p.add_argument("--mask", help="process only voxels inside this mask (default: automatic "
                                  "head mask, generously dilated)")
    p.add_argument("--all-voxels", action="store_true", help="process every voxel (slower)")
    p.add_argument("--extent", help="window size, e.g. 5,5,5 (default: smallest odd cube with "
                                    "at least as many voxels as volumes)")
    p.add_argument("--estimator", choices=["exp1", "exp2"], default="exp2",
                   help="noise estimator: exp1 = Veraart 2016, exp2 = Cordero-Grande 2019 (default)")
    a = p.parse_args(argv)

    image = load_nifti(a.input)
    if len(image.shape) != 4:
        print("error: input must be a 4D series", file=sys.stderr)
        return 2
    data = image.get_data()
    if a.mask:
        mask = _load_mask(a.mask, image)
    elif a.all_voxels:
        mask = np.ones(data.shape[:3], bool)
    else:
        mask = ndimage.binary_dilation(brain_mask(data.mean(axis=-1)), iterations=3)
    extent = tuple(int(v) for v in a.extent.split(",")) if a.extent else None
    if extent and len(extent) == 1:
        extent = extent * 3

    res = mppca(data, mask=mask, extent=extent, estimator=a.estimator,
                progress=_progress("denoising"))
    save_like(res.data, image, a.output)
    if a.noise:
        save_like(res.sigma, image, a.noise)
    if a.residual:
        save_like(data - res.data, image, a.residual)

    inner = brain_mask(data.mean(axis=-1))
    sig_in = res.sigma[inner & mask]
    summary = {
        "window": list(res.extent),
        "voxels_processed": int(mask.sum()),
        "median_sigma_in_brain": round(float(np.median(sig_in)), 4) if sig_in.size else None,
        "median_signal_components": int(np.median(res.n_signal[inner & mask])) if sig_in.size else None,
        "n_volumes": int(data.shape[3]),
    }
    b0_est = float(np.median(data[inner][:, 0])) if inner.any() else float("nan")
    if sig_in.size:
        summary["snr_first_volume"] = round(b0_est / summary["median_sigma_in_brain"], 1)
    write_provenance(a.output, "denoise_mppca", [a.input],
                     {"extent": list(res.extent), "estimator": a.estimator,
                      "mask": a.mask or ("all voxels" if a.all_voxels else "automatic")},
                     ["mppca"] + (["mppca_exp2"] if a.estimator == "exp2" else []), summary)
    print(json.dumps(summary, indent=2))
    return 0


# ----------------------------------------------------------------------------- topup-like
def sdc_main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="dmri-sdc",
        description="Susceptibility distortion correction from a reversed phase-encoding pair "
                    "(the model of FSL topup; Andersson et al. 2003). Estimates the field from the "
                    "main series' b0 volumes and a reverse phase-encoded b0, checks the "
                    "phase-encoding axis against the images, and corrects every volume of the "
                    "main series. Without a reverse scan, --t1 uses the subject's T1 instead "
                    "(experimental). Run after denoising and Gibbs removal.")
    p.add_argument("main", help="main diffusion series (.nii/.nii.gz)")
    p.add_argument("reverse", nargs="?", help="reverse phase-encoded scan (b0 volume(s), or a full "
                                              "series); omit when using --t1")
    p.add_argument("--t1", help="no reverse scan: correct using the subject's T1 instead "
                                "(see --t1-method)")
    p.add_argument("--t1-method", choices=("synb0", "register"), default="synb0",
                   help="with --t1: 'synb0' (default) synthesises an undistorted b0 with Synb0-DisCo "
                        "(needs pip install \"dmriplat[synb0]\" and 'dmri-models install synb0'); "
                        "'register' registers the b0 to the T1 along the phase-encoding axis, no models "
                        "needed. Both are experimental (see the manual's validation).")
    p.add_argument("--models-dir", help="folder holding the Synb0 models (default "
                                        "~/.dmriplat/models/synb0 or $DMRIPLAT_MODELS/synb0)")
    p.add_argument("-o", "--out", required=True, help="output folder")
    p.add_argument("--main-bval", help="b-values of the main series (default <stem>.bval)")
    p.add_argument("--main-bvec", help="b-vectors of the main series (copied to the output)")
    p.add_argument("--reverse-bval", help="b-values of the reverse scan (default <stem>.bval if "
                                          "present; otherwise all its volumes are used as b0)")
    p.add_argument("--main-json", help="sidecar of the main series (default <stem>.json)")
    p.add_argument("--reverse-json", help="sidecar of the reverse scan (default <stem>.json)")
    p.add_argument("--main-pe", help="override phase encoding of the main series, e.g. j-")
    p.add_argument("--reverse-pe", help="override phase encoding of the reverse scan, e.g. j")
    p.add_argument("--main-readout", type=float, help="override total readout time (s)")
    p.add_argument("--reverse-readout", type=float, help="override total readout time (s)")
    p.add_argument("--no-pe-check", action="store_true",
                   help="skip checking the phase-encoding axis against the images (faster)")
    a = p.parse_args(argv)
    from .sdc import run_sdc
    try:
        res = run_sdc(a.main, a.reverse, a.out, t1=a.t1,
                      models_directory=Path(a.models_dir) if a.models_dir else None,
                      main_bval=a.main_bval, main_bvec=a.main_bvec,
                      reverse_bval=a.reverse_bval, main_json=a.main_json,
                      reverse_json=a.reverse_json, main_pe=a.main_pe, reverse_pe=a.reverse_pe,
                      main_readout=a.main_readout, reverse_readout=a.reverse_readout,
                      check_pe=not a.no_pe_check, t1_method=a.t1_method,
                      log=lambda m: print(m, file=sys.stderr))
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print("Wrote: " + ", ".join(Path(v).name for v in res.outputs.values()))
    return 1 if any(f.level == "error" for f in res.findings) else 0


# ----------------------------------------------------------------------------- eddy
def eddy_main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="dmri-eddy",
        description="Eddy-current and head-motion correction with outlier-slice replacement and "
                    "b-vector rotation (the model of FSL eddy; Andersson & Sotiropoulos 2016). Give "
                    "the field map from dmri-sdc with --field so susceptibility, motion and eddy "
                    "currents are corrected in a single resampling. Input: the denoised, "
                    "de-ringed series (not the dmri-sdc output, which is already resampled).")
    p.add_argument("dwi", help="diffusion series (.nii/.nii.gz)")
    p.add_argument("-o", "--out", required=True, help="output folder")
    p.add_argument("--bval", help="b-values (default <stem>.bval)")
    p.add_argument("--bvec", help="b-vectors (default <stem>.bvec)")
    p.add_argument("--json", dest="sidecar", help="sidecar (default <stem>.json)")
    p.add_argument("--pe-dir", help="phase-encoding direction if no sidecar, e.g. j-")
    p.add_argument("--readout-time", type=float, help="total readout time (s), needed with --field")
    p.add_argument("--field", help="susceptibility field in Hz from dmri-sdc (_sdc_field_hz.nii.gz)")
    p.add_argument("--ec-model", choices=["linear", "quadratic"], default="linear",
                   help="eddy-current field model (default linear)")
    p.add_argument("--iterations", type=int, default=5, help="outer iterations (default 5)")
    p.add_argument("--no-outlier-replacement", action="store_true",
                   help="do not detect and replace slices with signal dropout")
    p.add_argument("--slice-axis", choices=["i", "j", "k"],
                   help="slice axis (default from SliceEncodingDirection, else k)")
    a = p.parse_args(argv)
    from .eddy_workflow import run_eddy
    try:
        res = run_eddy(a.dwi, a.out, bval=a.bval, bvec=a.bvec, sidecar=a.sidecar, pe_dir=a.pe_dir,
                       readout_time=a.readout_time, field_hz=a.field, order=a.ec_model,
                       iterations=a.iterations, replace_outliers=not a.no_outlier_replacement,
                       slice_axis=None if a.slice_axis is None else "ijk".index(a.slice_axis),
                       log=lambda m: print(m, file=sys.stderr))
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"motion": res["report"]["motion"], "outliers": res["report"]["outliers"]}, indent=2))
    print("Wrote: " + ", ".join(Path(v).name for v in res["outputs"].values()))
    return 0


# ----------------------------------------------------------------------------- degibbs
_AXIS_CODE = {"i": 0, "j": 1, "k": 2}


def degibbs_main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="dmri-degibbs",
        description="Gibbs ringing removal by local subvoxel shifts (Kellner et al. 2016). Run "
                    "after denoising and before any step that interpolates the data.")
    p.add_argument("input", help="3D or 4D image (.nii/.nii.gz)")
    p.add_argument("output", help="de-ringed image")
    p.add_argument("--slice-axis", choices=["0", "1", "2", "i", "j", "k"],
                   help="axis along which slices were acquired (default: from the sidecar's "
                        "SliceEncodingDirection, else 2 = axial-style storage)")
    p.add_argument("--json", dest="sidecar", help="sidecar of the original acquisition")
    a = p.parse_args(argv)

    image = load_nifti(a.input)
    sidecar = Path(a.sidecar) if a.sidecar else find_sidecar(Path(a.input))
    meta = {}
    if sidecar and sidecar.exists():
        try:
            meta = json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            meta = {}
    if a.slice_axis is not None:
        axis = int(a.slice_axis) if a.slice_axis.isdigit() else _AXIS_CODE[a.slice_axis]
        axis_source = "user"
    elif "SliceEncodingDirection" in meta:
        axis = _AXIS_CODE[str(meta["SliceEncodingDirection"]).strip("-+")[0]]
        axis_source = "sidecar"
    else:
        axis, axis_source = 2, "default"

    notes = []
    from .sidecar import partial_fourier
    pf = partial_fourier(meta.get("PartialFourier"))
    if pf is not None and pf < 1:
        notes.append(f"Partial Fourier ({pf}) was used. The subvoxel-shift method assumes fully "
                     "sampled k-space and will remove ringing only partly along the "
                     "phase-encoding direction.")
    for n in notes:
        print("note: " + n, file=sys.stderr)

    out = degibbs(image.get_data(), slice_axis=axis, progress=_progress("de-ringing"))
    save_like(out, image, a.output)
    summary = {"slice_axis": axis, "slice_axis_source": axis_source, "notes": notes}
    write_provenance(a.output, "degibbs_subvoxel_shift", [a.input],
                     {"slice_axis": axis, "n_shifts": 20, "tv_window": [1, 3]}, ["gibbs"], summary)
    print(json.dumps(summary, indent=2))
    return 0


# ----------------------------------------------------------------------------- bias field
def biascorrect_main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="dmri-biascorrect",
        description="Receive-field (bias) correction, N4 style (Tustison et al. 2010), estimated on "
                    "the mean low-b diffusion-weighted image and applied to every volume.")
    p.add_argument("input", help="4D diffusion series (after dmri-eddy)")
    p.add_argument("output", help="corrected series")
    p.add_argument("--bval", help="b-values (default <stem>.bval)")
    p.add_argument("--field", help="also write the estimated field here")
    p.add_argument("--spacing", type=float, default=100.0, help="B-spline knot spacing, mm (default 100)")
    a = p.parse_args(argv)
    from .gradcheck import brain_mask
    from .gradients import _read_matrix
    from .preproc.bias import correct, n4, reference_image
    image = load_nifti(a.input)
    stem = Path(a.input).name.replace(".nii.gz", "").replace(".nii", "")
    bval = Path(a.bval) if a.bval else Path(a.input).with_name(stem + ".bval")
    bvals = _read_matrix(bval).reshape(-1)
    data = image.get_data()
    ref, ref_desc = reference_image(data, bvals)
    mask = brain_mask(ref)
    res = n4(ref, mask, image.voxel_sizes, spacing_mm=(a.spacing,))
    save_like(correct(data, res.field), image, a.output)
    if a.field:
        save_like(res.field, image, a.field)
    lo, hi = np.percentile(res.field[mask], [1, 99])
    summary = {"reference": ref_desc, "spacing_mm": a.spacing, "iterations": res.iterations,
               "field_1st_99th_percentile": [round(float(lo), 3), round(float(hi), 3)]}
    write_provenance(a.output, "bias_correction_n4", [a.input], {"spacing_mm": a.spacing,
                     "reference": ref_desc}, ["n4"], summary)
    print(json.dumps(summary, indent=2))
    return 0


# ----------------------------------------------------------------------------- tensor
def tensor_main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="dmri-tensor",
        description="Diffusion tensor fit (iteratively reweighted linear least squares) with FA, MD, "
                    "AD, RD, principal direction, colour FA, S0 and goodness-of-fit maps.")
    p.add_argument("input", help="preprocessed 4D series")
    p.add_argument("-o", "--out", required=True, help="output folder")
    p.add_argument("--bval", help="b-values (default <stem>.bval)")
    p.add_argument("--bvec", help="b-vectors (default <stem>.bvec; use the rotated ones from dmri-eddy)")
    p.add_argument("--max-b", type=float, default=1500.0,
                   help="highest b-value included (default 1500; the tensor model fails above)")
    a = p.parse_args(argv)
    from .tensor_workflow import run_tensor
    res = run_tensor(a.input, a.out, bval=a.bval, bvec=a.bvec, max_b=a.max_b)
    print(json.dumps(res["summary"], indent=2))
    print("Wrote: " + ", ".join(Path(v).name for v in res["outputs"].values()))
    return 0

"""Command line: dmri-import dwi.nii.gz [options]"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .importer import import_dwi


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="dmri-import",
        description="Import and check a diffusion MRI NIfTI dataset. Gradient directions are "
                    "converted to a single RAS+ world frame; the gradient orientation is checked "
                    "automatically; a JSON report and clean gradient files are written.")
    p.add_argument("dwi", help="4D diffusion image (.nii or .nii.gz)")
    g = p.add_argument_group("gradients (default: <stem>.bval/.bvec next to the image)")
    g.add_argument("--bval", help="FSL-format b-value file")
    g.add_argument("--bvec", help="FSL-format b-vector file")
    g.add_argument("--grad", help="MRtrix-format gradient table (x y z b, world frame) instead of bval/bvec")
    g.add_argument("--b0-threshold", type=float, default=50.0,
                   help="b-values at or below this are treated as b=0 (default 50)")
    a = p.add_argument_group("acquisition (default: read from <stem>.json if present)")
    a.add_argument("--json", dest="sidecar", help="dcm2niix/BIDS JSON sidecar")
    a.add_argument("--pe-dir", help="phase-encoding direction in voxel axes: i, i-, j, j-, k, k-")
    a.add_argument("--readout-time", type=float, help="total readout time in seconds")
    c = p.add_argument_group("checks")
    c.add_argument("--no-gradcheck", action="store_true", help="skip the gradient orientation check")
    c.add_argument("--fix-gradients", action="store_true",
                   help="apply the gradient correction if the check finds a clear flip/swap")
    c.add_argument("--no-value-check", action="store_true", help="skip per-volume intensity checks")
    c.add_argument("--b0-reference", action="store_true",
                   help="the image is a b=0-only reference scan (e.g. reverse phase-encoded) "
                        "for distortion correction; gradient files are optional")
    p.add_argument("-o", "--out", default=".", help="output folder for report and gradient files")
    p.add_argument("-q", "--quiet", action="store_true", help="only print problems")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        res = import_dwi(args.dwi, bval=args.bval, bvec=args.bvec, grad=args.grad,
                         sidecar=args.sidecar, pe_dir=args.pe_dir, readout_time=args.readout_time,
                         b0_threshold=args.b0_threshold, check_values=not args.no_value_check,
                         run_gradcheck=not args.no_gradcheck, fix_gradients=args.fix_gradients,
                         b0_reference=args.b0_reference)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    rep = res.report()
    if not args.quiet:
        im, gr, acq = rep["image"], rep["gradients"], rep["acquisition"]
        print(f"Image        {Path(args.dwi).name}: {' × '.join(map(str, im['shape']))}, "
              f"{' × '.join(f'{v:g}' for v in im['voxel_sizes_mm'])} mm, stored {im['orientation']} "
              f"(orientation from {im['affine_source']})")
        shells = ", ".join(f"b={s['b']:g}×{s['count']}" for s in gr["shells"])
        print(f"Gradients    {gr['n_volumes']} volumes: {shells}")
        if acq["phase_encoding_voxel"]:
            print(f"Phase enc.   {acq['phase_encoding_voxel']} ({acq['phase_encoding_label']}), "
                  f"readout {acq['total_readout_time_s'] if acq['total_readout_time_s'] is not None else 'unknown'} s")
        if rep["gradient_check"]:
            gc = rep["gradient_check"]
            print(f"Grad. check  {gc['status']}: current {gc['current_mean_length_mm']} mm, "
                  f"best '{gc['best']}' {gc['best_mean_length_mm']} mm")
        print()
    for f in res.findings:
        if not args.quiet or f.level != "info":
            print(f)
    written = res.save(args.out)  # report is written even on error, so problems are on record
    if not args.quiet:
        print("\nWrote: " + ", ".join(Path(p).name for p in written.values()))
    return 0 if res.ok else 1


if __name__ == "__main__":
    sys.exit(main())

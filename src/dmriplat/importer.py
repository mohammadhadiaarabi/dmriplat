"""Import a diffusion dataset from NIfTI + gradient files into the platform's frame."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import __version__
from .checks import check_data_values, check_dataset
from .findings import Finding
from .gradcheck import GradCheckResult, check_gradients
from .gradients import B0_THRESHOLD, GradientTable
from .image import DWImage, load_nifti
from .sidecar import AcquisitionInfo, find_sidecar, read_acquisition


def _strip_nifti_ext(path: Path) -> Path:
    name = path.name
    for ext in (".nii.gz", ".nii"):
        if name.endswith(ext):
            return path.with_name(name[: -len(ext)])
    return path.with_suffix("")


@dataclass
class ImportResult:
    image: DWImage
    gradients: GradientTable  # final table (corrected if a fix was applied)
    acquisition: AcquisitionInfo
    gradcheck: GradCheckResult | None
    gradients_corrected: bool = False
    findings: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not any(f.level == "error" for f in self.findings)

    def report(self) -> dict:
        img, g = self.image, self.gradients
        return {
            "software": f"dmriplat {__version__}",
            "input": str(img.path),
            "status": "ok" if self.ok else "error",
            "image": {
                "shape": list(img.shape),
                "voxel_sizes_mm": [round(float(v), 4) for v in img.voxel_sizes],
                "orientation": img.orientation,
                "affine_source": img.affine_source,
                "affine_vox_to_ras_mm": np.round(img.affine, 6).tolist(),
                "obliquity_deg": round(img.obliquity_degrees, 3),
                "fsl_first_axis_flip": img.handedness_positive,
            },
            "gradients": {
                "source": g.source,
                "n_volumes": g.n,
                "b0_threshold": g.b0_threshold,
                "shells": [{"b": s["b"], "count": s["count"]} for s in g.shells()],
                "corrected": self.gradients_corrected,
            },
            "acquisition": self.acquisition.to_dict(img.affine),
            "gradient_check": None if self.gradcheck is None else self.gradcheck.to_dict(),
            "findings": [f.to_dict() for f in self.findings],
        }

    def save(self, out_dir: str | Path, stem: str | None = None) -> dict:
        """Write the report and canonical gradient files; returns written paths."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        stem = stem or _strip_nifti_ext(self.image.path).name
        paths = {
            "report": out / f"{stem}_import.json",
            "grad_mrtrix": out / f"{stem}.b",
            "bval": out / f"{stem}.bval",
            "bvec": out / f"{stem}.bvec",
        }
        paths["report"].write_text(json.dumps(self.report(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        self.gradients.save_mrtrix(paths["grad_mrtrix"])
        self.gradients.save_fsl(paths["bval"], paths["bvec"], self.image.affine)
        line = self.acquisition.topup_line(self.image.affine)
        if line:
            paths["acqparams"] = out / f"{stem}_acqparams.txt"
            paths["acqparams"].write_text(line + "\n", encoding="utf-8")
        return {k: str(v) for k, v in paths.items()}


def import_dwi(dwi: str | Path, *, bval: str | Path | None = None, bvec: str | Path | None = None,
               grad: str | Path | None = None, sidecar: str | Path | None = None,
               pe_dir: str | None = None, readout_time: float | None = None,
               b0_threshold: float = B0_THRESHOLD, check_values: bool = True,
               run_gradcheck: bool = True, fix_gradients: bool = False,
               b0_reference: bool = False,
               mask: np.ndarray | None = None) -> ImportResult:
    """Load and validate a diffusion dataset.

    Gradient files default to <stem>.bval / <stem>.bvec next to the image, and the
    sidecar to <stem>.json, matching dcm2niix output. ``b0_reference=True`` imports a
    b=0-only scan (e.g. reverse phase-encoded) used for distortion correction; its
    gradient files are optional.
    """
    dwi = Path(dwi)
    image = load_nifti(dwi)
    stem = _strip_nifti_ext(dwi)
    findings: list[Finding] = list(image.findings)

    # --- gradients -------------------------------------------------------------
    bval = Path(bval) if bval else stem.with_suffix(".bval")
    bvec = Path(bvec) if bvec else stem.with_suffix(".bvec")
    if grad is not None:
        table = GradientTable.from_mrtrix(grad, b0_threshold=b0_threshold)
    elif b0_reference and not (bval.exists() and bvec.exists()):
        table = GradientTable(np.zeros(image.n_volumes), np.zeros((image.n_volumes, 3)),
                              source="b0 reference (no gradient files)", b0_threshold=b0_threshold)
    else:
        missing = [p.name for p in (bval, bvec) if not p.exists()]
        if missing:
            raise FileNotFoundError(f"gradient file(s) not found: {', '.join(missing)} "
                                    "(pass --bval/--bvec or --grad)")
        table = GradientTable.from_fsl(bval, bvec, image.affine, b0_threshold=b0_threshold)

    # --- acquisition ---------------------------------------------------------------
    json_path = Path(sidecar) if sidecar else find_sidecar(dwi)
    acq = read_acquisition(json_path, pe_dir=pe_dir, readout_time=readout_time,
                           n_slices=image.shape[2] if len(image.shape) > 2 else None)
    if json_path is None and pe_dir is None:
        findings.append(Finding("info", "no_sidecar",
                                "No .json sidecar was found next to the image."))
    findings += acq.findings

    # --- checks ------------------------------------------------------------------------
    findings += check_dataset(image, table, b0_reference=b0_reference)
    fatal = any(f.level == "error" for f in findings)
    if check_values and not fatal:
        findings += check_data_values(image, table)
        fatal = any(f.level == "error" for f in findings)

    result_check = None
    corrected = False
    if run_gradcheck and not fatal and not b0_reference:
        try:
            result_check = check_gradients(image, table, mask=mask)
            findings.append(result_check.finding)
            if fix_gradients and result_check.status == "likely_wrong":
                table = table.transformed(result_check.best.matrix_world)
                corrected = True
                findings.append(Finding("info", "gradients_fixed",
                                        f"Gradient table corrected ({result_check.best.label})."))
        except ValueError as exc:
            findings.append(Finding("warning", "gradcheck_failed", f"Gradient check skipped: {exc}"))

    return ImportResult(image=image, gradients=table, acquisition=acq, gradcheck=result_check,
                        gradients_corrected=corrected, findings=findings)

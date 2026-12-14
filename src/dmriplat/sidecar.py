"""Acquisition parameters needed for distortion correction.

Sources, in priority order:
    1. values the user typed in (explicit arguments)
    2. the JSON sidecar written by dcm2niix (BIDS field names)
    3. nothing -> reported as missing, with an explanation

Phase encoding in the sidecar ("PhaseEncodingDirection": "j-") is relative to
the on-disk voxel axes. It is stored here both in that form and as a
RAS+ world-frame unit vector, with the conventional anatomical label
("AP" = encoded from Anterior towards Posterior).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .findings import Finding
from .image import rotation_from_affine

_AXES = {"i": 0, "j": 1, "k": 2}
_WORLD_LETTERS = (("L", "R"), ("P", "A"), ("I", "S"))  # (negative, positive) end of x, y, z


def parse_pe_direction(text: str) -> tuple[int, int]:
    """'j-' -> (1, -1); also accepts 'y-' style and plain axis letters."""
    t = str(text).strip().lower().replace("x", "i").replace("y", "j").replace("z", "k")
    if not t or t[0] not in _AXES or t[1:] not in ("", "-", "+"):
        raise ValueError(f"phase encoding direction {text!r} not understood "
                         "(expected one of i, i-, j, j-, k, k-)")
    return _AXES[t[0]], -1 if t.endswith("-") else 1


def world_label(vector: np.ndarray) -> str:
    """Anatomical label for an encoding direction: vector pointing to P -> 'AP'."""
    axis = int(np.argmax(np.abs(vector)))
    neg, pos = _WORLD_LETTERS[axis]
    return neg + pos if vector[axis] > 0 else pos + neg


@dataclass
class AcquisitionInfo:
    pe_axis: int | None = None  # voxel axis index (0, 1, 2)
    pe_sign: int | None = None  # +1 / -1
    total_readout_time: float | None = None  # seconds
    sources: dict = field(default_factory=dict)  # which source supplied each value
    metadata: dict = field(default_factory=dict)  # other useful sidecar fields
    findings: list = field(default_factory=list)

    @property
    def pe_voxel_code(self) -> str | None:
        if self.pe_axis is None:
            return None
        return "ijk"[self.pe_axis] + ("-" if self.pe_sign < 0 else "")

    def pe_world_vector(self, affine) -> np.ndarray | None:
        if self.pe_axis is None:
            return None
        return rotation_from_affine(affine)[:, self.pe_axis] * self.pe_sign

    def pe_world_label(self, affine) -> str | None:
        v = self.pe_world_vector(affine)
        return None if v is None else world_label(v)

    def topup_line(self, affine) -> str | None:
        """FSL topup/eddy acquisition-parameter row, with FSL's first-axis flip applied.

        Matches MRtrix3 (core/metadata/phase_encoding.h, save_topup).
        """
        if self.pe_axis is None or self.total_readout_time is None:
            return None
        vec = np.zeros(3)
        vec[self.pe_axis] = self.pe_sign
        if np.linalg.det(rotation_from_affine(affine)) > 0:
            vec[0] = -vec[0]
        return " ".join(str(int(v)) for v in vec + 0.0) + f" {self.total_readout_time:.6g}"

    def to_dict(self, affine) -> dict:
        v = self.pe_world_vector(affine)
        return {
            "phase_encoding_voxel": self.pe_voxel_code,
            "phase_encoding_world_vector": None if v is None else [round(float(x), 6) for x in v],
            "phase_encoding_label": self.pe_world_label(affine),
            "total_readout_time_s": self.total_readout_time,
            "topup_acqparams_line": self.topup_line(affine),
            "sources": self.sources,
            "metadata": self.metadata,
        }


_KEEP = ("Manufacturer", "ManufacturersModelName", "MagneticFieldStrength", "EchoTime",
         "RepetitionTime", "MultibandAccelerationFactor", "ParallelReductionFactorInPlane",
         "PartialFourier", "SliceEncodingDirection", "SeriesDescription", "ProtocolName",
         "ConversionSoftware", "ConversionSoftwareVersion")


def find_sidecar(nifti_path: Path) -> Path | None:
    name = nifti_path.name
    for ext in (".nii.gz", ".nii"):
        if name.endswith(ext):
            candidate = nifti_path.with_name(name[: -len(ext)] + ".json")
            return candidate if candidate.exists() else None
    return None


def read_acquisition(json_path: Path | None = None, *, pe_dir: str | None = None,
                     readout_time: float | None = None,
                     n_slices: int | None = None) -> AcquisitionInfo:
    info = AcquisitionInfo()
    meta: dict = {}
    if json_path is not None:
        try:
            meta = json.loads(Path(json_path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            info.findings.append(Finding("warning", "sidecar_unreadable",
                                         f"Could not read sidecar {Path(json_path).name}: {exc}"))
            meta = {}
    info.metadata = {k: meta[k] for k in _KEEP if k in meta}

    # --- phase-encoding direction --------------------------------------------
    if pe_dir is not None:
        info.pe_axis, info.pe_sign = parse_pe_direction(pe_dir)
        info.sources["phase_encoding"] = "user"
    elif "PhaseEncodingDirection" in meta:
        info.pe_axis, info.pe_sign = parse_pe_direction(meta["PhaseEncodingDirection"])
        info.sources["phase_encoding"] = "sidecar"
    elif "PhaseEncodingAxis" in meta:
        info.findings.append(Finding(
            "warning", "pe_polarity_unknown",
            f"The sidecar gives the phase-encoding axis ({meta['PhaseEncodingAxis']}) but not "
            "its polarity (common for some scanner vendors). Enter the full direction, "
            "e.g. j or j-, so distortion correction knows which way the image is stretched."))
        info.metadata["PhaseEncodingAxis"] = meta["PhaseEncodingAxis"]

    # --- total readout time --------------------------------------------------
    if readout_time is not None:
        info.total_readout_time = float(readout_time)
        info.sources["total_readout_time"] = "user"
    elif "TotalReadoutTime" in meta:
        info.total_readout_time = float(meta["TotalReadoutTime"])
        info.sources["total_readout_time"] = "sidecar"
    elif "EffectiveEchoSpacing" in meta and ("ReconMatrixPE" in meta or "AcquisitionMatrixPE" in meta):
        n_pe = meta.get("ReconMatrixPE", meta.get("AcquisitionMatrixPE"))
        info.total_readout_time = float(meta["EffectiveEchoSpacing"]) * (int(n_pe) - 1)
        info.sources["total_readout_time"] = "computed: EffectiveEchoSpacing × (ReconMatrixPE − 1)"
    elif "WaterFatShift" in meta:
        # Philips: the water–fat shift (pixels) is the 3.4 ppm water–fat frequency difference
        # times the readout time per pixel bandwidth, so TRT = WFS / (3.4e-6 · γ̄ · B0).
        b0 = meta.get("MagneticFieldStrength")
        assumed = b0 is None
        b0 = float(b0) if b0 is not None else 3.0
        info.total_readout_time = float(meta["WaterFatShift"]) / (3.4e-6 * 42.576e6 * b0)
        info.sources["total_readout_time"] = (f"computed: WaterFatShift / (3.4 ppm × 42.576 MHz/T × {b0:g} T)"
                                              + (" — field strength not in sidecar, 3 T assumed" if assumed else ""))

    if info.total_readout_time is not None and not (0.005 <= info.total_readout_time <= 0.5):
        info.findings.append(Finding(
            "warning", "readout_time_implausible",
            f"Total readout time {info.total_readout_time:g} s is outside the usual "
            "0.005–0.5 s range for diffusion EPI; check its units (seconds expected)."))

    if info.pe_axis is None:
        info.findings.append(Finding(
            "warning", "pe_missing",
            "Phase-encoding direction is unknown. It is required for susceptibility "
            "distortion correction (the topup step). Provide it with --pe-dir "
            "(for example j-) or supply the dcm2niix .json sidecar."))
    if info.total_readout_time is None:
        info.findings.append(Finding(
            "info", "readout_time_missing",
            "Total readout time is unknown. Distortion correction still works with a "
            "nominal value when all scans share the same readout, but field-map values "
            "in Hz will not be physically scaled."))

    if "SliceTiming" in meta:
        st = meta["SliceTiming"]
        info.metadata["n_slice_times"] = len(st)
        if n_slices is not None and len(st) != n_slices:
            info.findings.append(Finding(
                "warning", "slice_timing_mismatch",
                f"Sidecar lists {len(st)} slice times but the image has {n_slices} slices; "
                "the sidecar may belong to a different scan."))
    return info


def partial_fourier(value) -> float | None:
    """BIDS PartialFourier as a fraction: 0.875, "0.875", "7/8" (MPI LEMON) or "6/8"; None if absent
    or unreadable."""
    if value is None:
        return None
    try:
        if isinstance(value, str) and "/" in value:
            num, den = value.split("/", 1)
            return float(num) / float(den)
        return float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return None

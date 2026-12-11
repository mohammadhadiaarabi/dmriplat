"""NIfTI loading with explicit, checked orientation handling."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import nibabel as nib
import numpy as np

from .findings import Finding

# sform/qform are considered to disagree if any voxel corner moves by more than this (mm)
AFFINE_MISMATCH_MM = 0.01
# images whose axes deviate from the nearest scanner axis by more than this are "oblique"
OBLIQUE_DEGREES = 1.0


@dataclass
class DWImage:
    """An image on disk plus its validated voxel-to-world (RAS+ mm) affine.

    Voxel data is loaded lazily; ``affine`` is the on-disk transform, which is
    the one every external convention (FSL bvecs, topup, BIDS) is defined against.
    """

    path: Path
    affine: np.ndarray  # 4x4, voxel index -> RAS+ world mm
    shape: tuple
    affine_source: str  # "sform", "qform" or "none"
    findings: list = field(default_factory=list)
    _nifti: object = field(default=None, repr=False)

    # ---- geometry -------------------------------------------------------
    @property
    def voxel_sizes(self) -> np.ndarray:
        return np.linalg.norm(self.affine[:3, :3], axis=0)

    @property
    def rotation(self) -> np.ndarray:
        """Orthonormal direction-cosine matrix: column k = world direction of voxel axis k."""
        return rotation_from_affine(self.affine)

    @property
    def orientation(self) -> str:
        """Axis codes such as 'LAS' or 'RAS' (direction each voxel axis increases toward)."""
        return "".join(nib.aff2axcodes(self.affine))

    @property
    def handedness_positive(self) -> bool:
        """True when det(rotation) > 0 (e.g. RAS storage); triggers FSL's first-axis flip."""
        return bool(np.linalg.det(self.rotation) > 0)

    @property
    def obliquity_degrees(self) -> float:
        return obliquity_degrees(self.rotation)

    @property
    def n_volumes(self) -> int:
        return self.shape[3] if len(self.shape) >= 4 else 1

    # ---- data -------------------------------------------------------------
    def get_volume(self, index: int) -> np.ndarray:
        """One 3D volume as float32, read without loading the whole series."""
        proxy = self._nifti.dataobj
        if len(self.shape) == 3:
            if index != 0:
                raise IndexError("3D image has only volume 0")
            return np.asarray(proxy, dtype=np.float32)
        return np.asarray(proxy[..., index], dtype=np.float32)

    def get_data(self) -> np.ndarray:
        return np.asarray(self._nifti.dataobj, dtype=np.float32)


def save_like(data: np.ndarray, reference: DWImage, path: str | Path) -> Path:
    """Write ``data`` (float32) with exactly the reference image's geometry.

    Both sform and qform are set to the affine that was used on import, so no tool can
    pick a different orientation for the output than the one used for processing.
    """
    path = Path(path)
    img = nib.Nifti1Image(np.asarray(data, dtype=np.float32), reference.affine)
    code = 1 if reference.affine_source != "none" else 0
    img.set_sform(reference.affine, code=code)
    img.set_qform(reference.affine, code=code)
    src = reference._nifti.header if reference._nifti is not None else None
    if src is not None:
        zooms = src.get_zooms()
        if len(zooms) >= 4 and img.ndim == 4:
            img.header.set_zooms(img.header.get_zooms()[:3] + (zooms[3],))
        img.header.set_xyzt_units(*src.get_xyzt_units())
        img.header["descrip"] = src["descrip"]
    nib.save(img, str(path))
    return path


def rotation_from_affine(affine: np.ndarray) -> np.ndarray:
    """Nearest orthonormal matrix to the voxel-size-normalised linear part.

    Uses the polar decomposition, so a small shear in the header cannot leak
    non-orthogonality into gradient directions. Matches MRtrix3, which stores
    the transform with voxel sizes factored out.
    """
    linear = np.asarray(affine, float)[:3, :3]
    scaled = linear / np.linalg.norm(linear, axis=0)
    u, _, vt = np.linalg.svd(scaled)
    return u @ vt


def obliquity_degrees(rotation: np.ndarray) -> float:
    """Largest angle between a voxel axis and its closest scanner axis."""
    cosines = np.max(np.abs(rotation), axis=0).clip(-1.0, 1.0)
    return float(np.degrees(np.arccos(cosines)).max())


def load_nifti(path: str | Path) -> DWImage:
    """Load a NIfTI file, choosing and validating the orientation header."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    img = nib.load(str(path))
    if not isinstance(img, (nib.Nifti1Image, nib.Nifti2Image)):
        raise ValueError(f"{path.name} is not a NIfTI-1/2 image")
    hdr = img.header
    sform, scode = hdr.get_sform(coded=True)
    qform, qcode = hdr.get_qform(coded=True)
    findings: list[Finding] = []

    if scode and scode > 0:
        affine, source = sform, "sform"
    elif qcode and qcode > 0:
        affine, source = qform, "qform"
    else:
        affine, source = img.affine, "none"
        findings.append(Finding(
            "warning", "no_orientation",
            "The image header has neither a valid sform nor qform, so its orientation "
            "in the scanner is unknown. A default orientation was assumed; check "
            "left-right labelling carefully before trusting any result."))

    if scode and scode > 0 and qcode and qcode > 0:
        corners = np.array([[i, j, k, 1.0]
                            for i in (0, img.shape[0] - 1)
                            for j in (0, img.shape[1] - 1)
                            for k in (0, img.shape[2] - 1)]).T
        drift = np.abs((sform - qform) @ corners)[:3].max()
        if drift > AFFINE_MISMATCH_MM:
            findings.append(Finding(
                "warning", "sform_qform_mismatch",
                f"The two orientation headers (sform and qform) disagree by up to "
                f"{drift:.2f} mm. The sform was used, as MRtrix3, FSL and nibabel do; "
                "if the image was edited by a tool that only updates one header, "
                "this may be the wrong choice."))

    affine = np.asarray(affine, dtype=float)
    image = DWImage(path=path, affine=affine, shape=tuple(int(s) for s in img.shape),
                    affine_source=source, findings=findings, _nifti=img)

    if not np.all(np.isfinite(affine)) or abs(np.linalg.det(affine[:3, :3])) < 1e-9:
        raise ValueError(f"{path.name}: orientation matrix is singular or not finite")
    angle = image.obliquity_degrees
    if angle > OBLIQUE_DEGREES:
        findings.append(Finding(
            "info", "oblique",
            f"The slices are tilted {angle:.1f}° from the scanner axes (oblique "
            "acquisition). This is handled correctly, but some external tools "
            "silently ignore obliquity."))
    vs = image.voxel_sizes
    if vs.max() / vs.min() > 1.5:
        findings.append(Finding(
            "info", "anisotropic_voxels",
            "Voxels are anisotropic ({}) mm; tractography step sizes will use the "
            "smallest dimension.".format(" × ".join(f"{v:.2f}" for v in vs))))
    return image

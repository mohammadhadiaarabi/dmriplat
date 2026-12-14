"""dmri-tensor workflow: fit, write maps, summarise."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .gradcheck import brain_mask, brain_mask_full
from .gradients import GradientTable
from .image import load_nifti, save_like
from .models.dti import fit_tensor
from .provenance import write_provenance


def _stem(path: Path) -> str:
    for ext in (".nii.gz", ".nii"):
        if path.name.endswith(ext):
            return path.name[: -len(ext)]
    return path.stem


def run_tensor(dwi, out_dir, *, bval=None, bvec=None, max_b: float = 1500.0, mask=None) -> dict:
    dwi, out = Path(dwi), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    img = load_nifti(dwi)
    stem = _stem(dwi)
    grad = GradientTable.from_fsl(Path(bval) if bval else dwi.with_name(stem + ".bval"),
                                  Path(bvec) if bvec else dwi.with_name(stem + ".bvec"), img.affine)
    data = img.get_data()
    if mask is None:
        mask = brain_mask_full(data[..., ~grad.is_b0].mean(-1))
    note = None
    b = np.asarray(grad.bvals, float)
    if ((b > 50) & (b <= max_b)).sum() < 6:  # e.g. single-shell HARDI at b = 3000: use the lowest shell
        lowest = float(np.min(b[b > 50]))
        note = (f"no diffusion-weighted volumes at b ≤ {max_b:.0f}; tensor fitted on the lowest shell "
                f"(b ≈ {lowest:.0f}), where the Gaussian model underestimates diffusivities")
        max_b = lowest + 100
    fit = fit_tensor(data, grad.bvals, grad.bvecs, mask, max_b=max_b)
    maps = {"FA": fit.fa, "MD": fit.md, "AD": fit.ad, "RD": fit.rd, "S0": fit.s0,
            "V1": fit.v1, "colourFA": fit.colour_fa(img.affine), "tensor": fit.tensor,
            "residual": fit.residual_rms, "mask": mask.astype(np.float32)}
    outputs = {}
    for name, arr in maps.items():
        p = out / f"{stem}_{name}.nii.gz"
        save_like(np.asarray(arr, np.float32), img, p)
        outputs[name] = str(p)
    fa, md = fit.fa[mask], fit.md[mask]
    wm = mask & (fit.fa > 0.5)
    summary = {
        "volumes_used": int(len(fit.used)), "max_b": max_b, "note": note, "brain_voxels": int(mask.sum()),
        "FA_median_brain": round(float(np.median(fa)), 3),
        "FA_99th_percentile": round(float(np.percentile(fa, 99)), 3),
        "MD_median_white_matter_mm2_s": round(float(np.median(fit.md[wm])), 7) if wm.any() else None,
        "negative_eigenvalue_fraction": round(float((fit.evals[mask][:, 2] < 0).mean()), 5),
        "residual_rms_median": round(float(np.median(fit.residual_rms[mask])), 4),
        "volume_residual": [round(float(x), 4) for x in fit.volume_residual],
        "volume_indices": fit.used.tolist(),
        "conventions": "tensor in MRtrix order (Dxx,Dyy,Dzz,Dxy,Dxz,Dyz), RAS+ world frame, mm²/s; "
                       "V1 in world frame; colour FA by image axes",
    }
    (out / f"{stem}_tensor.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    outputs["report"] = str(out / f"{stem}_tensor.json")
    write_provenance(out / f"{stem}_FA.nii.gz", "tensor_fit", [str(dwi)],
                     {"method": "iteratively reweighted linear least squares (2 passes)", "max_b": max_b},
                     ["dti", "dti_wls"], {k: summary[k] for k in ("FA_median_brain", "residual_rms_median")})
    return {"summary": {k: v for k, v in summary.items() if k not in ("volume_residual", "volume_indices")},
            "outputs": outputs, "fit": fit}

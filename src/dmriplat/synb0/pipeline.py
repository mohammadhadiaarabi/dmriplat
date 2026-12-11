"""T1 + distorted b0 → synthetic undistorted b0 (Synb0-DisCo), in the b0's own grid.

Steps follow Synb0-DISCO's prepare_input.sh / inference.py, with each external tool
replaced by a dmriplat module:
  FreeSurfer N3 + mri_normalize  → anat.prepare_t1 (bias correction, WM = 110)
  FSL epi_reg (b0 → T1)          → register (rigid, mutual information)
  ANTs affine (T1 → MNI)         → register (12 dof, inside prepare_t1)
  resampling to the 2.5 mm grid  → register.resample (trilinear, as in the original)
  PyTorch inference × 5 folds    → ONNX Runtime ensemble (network.Synb0Ensemble)
Input conventions (padding, axis order, intensity scaling) match inference.py exactly.
"""

from __future__ import annotations

from dataclasses import dataclass

import nibabel as nib
import numpy as np
from scipy import ndimage

from ..anat import PreparedT1, prepare_t1
from ..gradcheck import brain_mask
from ..register import correlation_ratio, register, resample
from .models import model_paths
from .network import Synb0Ensemble

PAD = ((2, 1), (3, 2), (2, 1))  # inference.py: (x, y, z) padding to 80 × 96 × 80
T1_SCALE = 150.0  # inference.py: T1 mapped from [0, 150] to [-1, 1]


@dataclass
class Synb0Result:
    synthetic_b0: np.ndarray  # undistorted b0 estimate, on the b0 grid
    valid: np.ndarray  # where the synthetic image is defined (inside network grid & T1 FOV)
    b0_to_t1: np.ndarray  # b0 world → T1 world (rigid)
    template_to_t1: np.ndarray  # template world → T1 world (affine)
    t1: PreparedT1
    network_inputs: tuple  # (b0, T1) on the 2.5 mm template grid, for QA


def network_input(b0_grid: np.ndarray, t1_grid: np.ndarray):
    """Arrays on the 2.5 mm template grid (x, y, z) → model input and the b0 scale."""
    b0p = np.pad(b0_grid, PAD)
    t1p = np.pad(t1_grid, PAD)
    b0_max = float(np.percentile(b0p, 99))
    to_torch = lambda a: a.transpose(2, 0, 1)[None, None]  # (1, 1, z, x, y)  # noqa: E731
    x = np.concatenate([to_torch(b0p / b0_max * 2 - 1), to_torch(t1p / T1_SCALE * 2 - 1)], axis=1)
    return x.astype(np.float32), b0_max


def network_output(y: np.ndarray, b0_max: float) -> np.ndarray:
    """Model output (1, 1, z, x, y) → b0 intensities on the template grid (x, y, z)."""
    y = (y + 1) / 2 * b0_max
    y = y[0, 0, 2:-1, 2:-1, 3:-2]  # undo padding (z, x, y)
    return y.transpose(1, 2, 0)


def align_b0_to_t1(b0: np.ndarray, b0_affine: np.ndarray, prep: PreparedT1, t1_affine: np.ndarray,
                   init=None):
    """Rigid b0 → T1 alignment inside the brain, scored by correlation ratio (FLIRT's
    cross-modal default), starting from the header coordinates. Returns Registration."""
    b0 = np.asarray(b0, float)
    b0_mask = ndimage.binary_erosion(brain_mask(b0), iterations=1)
    return register(b0, b0_affine, prep.normalised, t1_affine, dof=6, fixed_mask=b0_mask,
                    init=init, metric=correlation_ratio,
                    levels=((6.0, 4.0, 30000), (3.0, 2.5, 60000), (1.5, 2.5, 100000)))


def synthesize_b0(b0: np.ndarray, b0_affine: np.ndarray, t1: np.ndarray, t1_affine: np.ndarray,
                  models_directory=None, log=print, prepared_t1: PreparedT1 | None = None,
                  b0_to_t1: np.ndarray | None = None) -> Synb0Result:
    """``prepared_t1`` / ``b0_to_t1`` skip those steps when already computed."""
    paths = model_paths(models_directory)
    grid = nib.load(str(paths["template_2_5mm"]))
    if prepared_t1 is None:
        tpl = nib.load(str(paths["template_1mm"]))
        tpl_brain = nib.load(str(paths["template_brain_1mm"]))
        log("preparing T1 (template alignment, bias correction, intensity normalisation)…")
        prep = prepare_t1(np.asarray(t1, float), t1_affine, np.asarray(tpl.dataobj, float),
                          tpl.affine, np.asarray(tpl_brain.dataobj, float) > 1, log=log)
    else:
        prep = prepared_t1
    b0 = np.asarray(b0, float)
    if b0_to_t1 is None:
        log("aligning b0 to T1 (rigid, correlation ratio)…")
        reg = align_b0_to_t1(b0, b0_affine, prep, t1_affine)
        log(f"   b0 → T1: correlation ratio {reg.history[-1]['nmi']:.3f}")
        b0_to_t1 = reg.matrix

    g_shape, g_aff = grid.shape, grid.affine
    t_tpl = prep.to_template.matrix
    t1_grid = resample(prep.normalised, t1_affine, g_shape, g_aff, t_tpl, order=1)
    b0_grid = resample(b0, b0_affine, g_shape, g_aff, np.linalg.inv(b0_to_t1) @ t_tpl, order=1)

    log("running the Synb0 networks (5 folds)…")
    x, b0_max = network_input(b0_grid, t1_grid)
    ens = Synb0Ensemble(paths["onnx"])
    y = ens.run(x, progress=lambda i, n: log(f"   fold {i}/{n} done"))
    synth_grid = network_output(y, b0_max)

    back = np.linalg.inv(t_tpl) @ b0_to_t1  # b0 world → T1 world → template world
    synth = resample(synth_grid, g_aff, b0.shape, b0_affine, back, order=3)
    inside_grid = resample(np.ones(g_shape), g_aff, b0.shape, b0_affine, back, order=0) > 0.5
    inside_t1 = resample(np.ones(t1.shape), t1_affine, b0.shape, b0_affine, b0_to_t1, order=0) > 0.5
    valid = ndimage.binary_erosion(inside_grid & inside_t1, iterations=2)
    return Synb0Result(synthetic_b0=np.clip(synth, 0, None) * valid, valid=valid,
                       b0_to_t1=b0_to_t1, template_to_t1=t_tpl, t1=prep,
                       network_inputs=(b0_grid, t1_grid))

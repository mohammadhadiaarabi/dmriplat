"""Preprocessing steps. All work in the image's own voxel grid: denoising and Gibbs removal
never resample; distortion correction moves signal only along the phase-encoding axis
within the same grid. Geometry is carried unchanged from input to output."""

from .denoise import mppca, default_extent, DenoiseResult  # noqa: F401
from .gibbs import degibbs  # noqa: F401
from .normalize import gain_to_reference  # noqa: F401
from .susceptibility import estimate_field, unwarp, FieldEstimate  # noqa: F401

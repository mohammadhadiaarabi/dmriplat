"""dmriplat: coordinate-safe diffusion MRI platform (academic, non-commercial).

Internal convention (applies to every module):
    All spatial quantities live in RAS+ world coordinates, in millimetres
    (+x = subject Right, +y = Anterior, +z = Superior), the same frame as the
    NIfTI sform/qform and MRtrix3's "scanner" frame. Each image carries its
    4x4 voxel-to-world affine. Tool-specific conventions (FSL bvecs and topup
    tables, DSI Studio LPS, TrackVis voxmm, ...) are converted only at import
    or export time, never inside algorithms.
"""

__version__ = "0.34.0"

import os as _os

# Must be set before PyTorch is first imported (it is read at import): operations the Apple GPU
# does not implement then run on the CPU instead of raising.
_os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

# Windows: text defaults to the legacy code page (cp1252), which cannot hold characters dmriplat
# prints and writes (µ, ≥, →, ′ ...). Files are opened with encoding="utf-8" everywhere; here the
# printed output follows (it matters when a job's output goes to a log file), and the Python
# programs dmriplat starts (jobs, installs) run in UTF-8 mode.
import sys as _sys

if _sys.platform == "win32":
    _os.environ.setdefault("PYTHONUTF8", "1")
for _s in (_sys.stdout, _sys.stderr):
    try:
        if (_s.encoding or "").lower().replace("-", "") != "utf8":
            _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:   # not a text stream (e.g. replaced by a test runner)
        pass

from .image import DWImage, load_nifti  # noqa: F401
from .gradients import GradientTable  # noqa: F401
from .sidecar import AcquisitionInfo  # noqa: F401
from .importer import import_dwi, ImportResult  # noqa: F401

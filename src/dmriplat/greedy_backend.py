"""Optional fast linear registration with Greedy (Yushkevich et al.; ``picsl_greedy``, Apache-2.0).

dmriplat's own registration (``register.py``) is pure NumPy/SciPy and single-threaded; on a
T1 it is the slowest part of the anatomical stage. When the ``picsl_greedy`` package is
installed (``pip install picsl_greedy``: prebuilt wheels for macOS Apple Silicon and Intel,
Linux and Windows), the rigid T1 → DWI step uses Greedy too. The alignment to the MNI template is
FastWarp's (``nonlinear.py``); Greedy only gives it another start when its own start fails.

On AOMIC-PIOP2 sub-0001 (2 cores): T1 → template 12-dof affine at 2 mm 3 s instead of ≈ 150 s
(correlation with the template 0.628 vs 0.630), T1 → DWI rigid 6 s instead of ≈ 30 s
(the two matrices differ by 0.11 mm on average over the brain).

Greedy's matrices map fixed-image RAS world coordinates to moving-image RAS world coordinates,
the convention of ``register.Registration.matrix``. Set DMRIPLAT_REGISTRATION=native to use
dmriplat's own code.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np


class _Captured:
    def __init__(self):
        self.text = ""

    def tail(self, n: int = 5) -> str:
        return " | ".join(self.text.strip().splitlines()[-n:])


class _quiet:
    """Send the C++ library's own output (iteration tables, and the L-BFGS line-search notices
    such as "lbfgs Error: The line-search routine reaches the maximum number of evaluations",
    which mean that an optimisation level ended early, a routine event) to a temporary file
    instead of the terminal and the job log. The text is kept for error messages."""

    def __enter__(self):
        import sys
        self.cap = _Captured()
        self.f = tempfile.TemporaryFile(mode="w+b")
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except Exception:
            pass
        self.saved = [(fd, os.dup(fd)) for fd in (1, 2)]
        for fd, _ in self.saved:
            os.dup2(self.f.fileno(), fd)
        return self.cap

    def __exit__(self, *exc):
        import sys
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except Exception:
            pass
        try:                         # the C library's own buffers (Greedy's std::cout goes through
            import ctypes            # stdio): flush them while they still point at the capture file,
            ctypes.CDLL(None).fflush(None)   # or they appear at exit ("Final RAS Transform")
        except Exception:
            pass
        for fd, keep in self.saved:
            os.dup2(keep, fd)
            os.close(keep)
        self.f.seek(0)
        self.cap.text = self.f.read().decode("utf-8", "replace")
        self.f.close()
        return False


def available() -> bool:
    if os.environ.get("DMRIPLAT_REGISTRATION", "").lower() == "native":
        return False
    try:
        import picsl_greedy  # noqa: F401
        return True
    except ImportError:
        return False


def linear(fixed: np.ndarray, fixed_affine: np.ndarray, moving: np.ndarray, moving_affine: np.ndarray,
           dof: int = 12, fixed_mask: np.ndarray | None = None, metric: str = "NMI",
           iterations: str = "100x50x10", search: int = 0, init: np.ndarray | None = None) -> np.ndarray:
    """4×4 matrix: fixed world → moving world (RAS mm), as ``register.register(...).matrix``.

    ``search``: number of random rigid starting points Greedy tries first (0: start from the
    aligned image centres). ``init``: a starting matrix in the same convention (e.g. an earlier pass)."""
    import nibabel as nib
    from picsl_greedy import Greedy3D
    from .accel import n_workers
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        nib.save(nib.Nifti1Image(np.asarray(fixed, np.float32), fixed_affine), str(d / "f.nii.gz"))
        nib.save(nib.Nifti1Image(np.asarray(moving, np.float32), moving_affine), str(d / "m.nii.gz"))
        cmd = (f"-i {d / 'f.nii.gz'} {d / 'm.nii.gz'} -a -dof {int(dof)} -m {metric} -ia-image-centers "
               f"-n {iterations} -threads {max(1, n_workers())} -o {d / 'out.mat'}")
        if fixed_mask is not None:
            nib.save(nib.Nifti1Image(np.asarray(fixed_mask, np.uint8), fixed_affine), str(d / "fm.nii.gz"))
            cmd += f" -gm {d / 'fm.nii.gz'}"
        if init is not None:
            np.savetxt(d / "init.mat", np.asarray(init, float))
            cmd = cmd.replace(" -ia-image-centers", f" -ia {d / 'init.mat'}")
        if search:
            cmd += f" -search {int(search)} 30 5"
        with _quiet() as captured:
            try:
                Greedy3D().execute(cmd)
            except Exception as exc:
                raise RuntimeError(f"Greedy failed: {exc}; last output: {captured.tail()}") from exc
        M = np.loadtxt(d / "out.mat")
    if M.shape != (4, 4) or not np.all(np.isfinite(M)):
        raise RuntimeError("Greedy returned no valid matrix")
    return M


def plausible(M: np.ndarray, max_scale: float = 2.0) -> bool:
    """A guard before trusting the result: finite, not reflected, volume change within ×/÷ max_scale."""
    det = float(np.linalg.det(M[:3, :3]))
    return bool(np.all(np.isfinite(M)) and 1 / max_scale ** 3 < det < max_scale ** 3)

"""Run every GPU code path once on small synthetic data, on the real device.

The installer calls this. Checking only that PyTorch sees the GPU is not enough: in 0.12.2 the
eddy step converted a GPU tensor to float64, which Apple GPUs do not support, and the first real
subject crashed although the install check had passed. Here each step runs on the selected
device and its result is compared with the CPU (NumPy) code. A step that fails or disagrees is
reported; the pipeline would then fall back to the CPU for it (see ``accel.gpu_fallback``).

    python -m dmriplat.gpu_selftest            # exit code 0 = all GPU steps passed
"""

from __future__ import annotations

import sys
import time
import warnings

import numpy as np
from scipy import ndimage

from . import accel


def _phantom(shape=(28, 32, 24), seed=0):
    rng = np.random.default_rng(seed)
    i, j, k = np.indices(shape, dtype=float)
    c = [(n - 1) / 2 for n in shape]
    head = ((i - c[0]) / (0.42 * shape[0])) ** 2 + ((j - c[1]) / (0.42 * shape[1])) ** 2 + \
        ((k - c[2]) / (0.42 * shape[2])) ** 2 < 1
    tex = ndimage.gaussian_filter(rng.normal(size=shape), 1.5)
    return np.where(head, 100 + 400 * (tex - tex.min()) / np.ptp(tex), 0.0)


def _gibbs():
    from .preproc.gibbs import unring_2d
    img = np.zeros((32, 32, 2))
    img[8:24, 10:22] = 100
    k = np.fft.fft2(img, axes=(0, 1))
    k[np.abs(np.fft.fftfreq(32)) > 0.3] = 0
    rung = np.fft.ifft2(k, axes=(0, 1)).real
    gpu = unring_2d(rung)
    accel.set_device("cpu")
    ref = unring_2d(rung)
    return float(np.abs(gpu - ref).max() / np.abs(ref).max()) < 0.05


def _eddy():
    from .preproc.eddy import Geometry, VolumeParams
    from .preproc.eddy_torch import register_batch, resample_batch
    img = _phantom()
    aff = np.diag([2.5, 2.5, 2.5, 1.0])
    centre = (aff @ np.r_[(np.array(img.shape) - 1) / 2, 1])[:3]
    geom = Geometry(aff, img.shape, 1, centre, "linear")
    moved = np.stack([ndimage.shift(img, (0.8, 0, 0), order=1), img], -1)
    sample = np.argwhere(img > 0)[::3]
    est, info = register_batch(moved, np.stack([img, img], -1), geom, [VolumeParams(), VolumeParams()], sample,
                               1.0, [True, False], iterations=8)
    out = resample_batch(moved, geom, est)
    tx = abs(float(est[0].rigid[0]))
    return np.isfinite(out).all() and 1.0 < tx < 3.0 and abs(float(est[1].rigid[0])) < 0.5


def _noddi():
    from .models import noddi
    rng = np.random.default_rng(2)
    g = rng.normal(size=(60, 3))
    g /= np.linalg.norm(g, axis=1, keepdims=True)
    b = np.r_[0, 0, np.full(30, 1000.0), np.full(30, 2500.0)]
    g = np.r_[np.zeros((2, 3)), g]
    mu = np.tile([0.0, 0.0, 1.0], (40, 1))
    s = np.array([noddi.simulate(b, g, mu[0], 0.6, 0.3, 0.1) for _ in range(40)]) * 1000
    s = np.abs(s + rng.normal(0, 10, s.shape))
    gpu = noddi.fit_noddi(s, b, g, s[:, b == 0].mean(1), mu)
    accel.set_device("cpu")
    ref = noddi.fit_noddi(s, b, g, s[:, b == 0].mean(1), mu)
    return float(np.mean(np.abs(gpu.ndi - ref.ndi) < 0.02)) > 0.9


def _act():
    from .act import ProbParams, gmwmi_mask, track_probabilistic
    from .models.sh import sh_basis
    shape = (40, 12, 12)
    aff = np.diag([2.0, 2.0, 2.0, 1.0])
    fod = np.zeros(shape + (45,), np.float32)
    fod[:] = sh_basis(np.array([[1.0, 0, 0]]), 8)[0] * 0.3
    t = np.zeros(shape + (4,), np.float32)
    t[..., 2] = 1
    t[:3, ..., :] = [1, 0, 0, 0]
    t[-3:, ..., :] = [1, 0, 0, 0]
    mask = np.ones(shape, bool)
    sl, _ = track_probabilistic(fod, t, mask, aff, gmwmi_mask(t, mask),
                                ProbParams(n_tracts=40, batch=500, angle_deg=10, inferior_exit_mm=None))
    return len(sl) >= 20 and all(np.isfinite(s).all() for s in sl)


def _tractseg():
    try:
        from .tractseg.network import TractSegNet, TractSegTorch, build_onnx, random_weights
    except Exception:
        return None
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as d:
        try:
            path = build_onnx(random_weights(n_filt=4, n_cls=72, seed=1), Path(d) / "n.onnx")
        except Exception:
            return None                                       # onnx not installed: nothing to test
        x = np.random.default_rng(0).normal(0, 0.5, (2, 9, 144, 144)).astype(np.float32)
        gpu = TractSegTorch(path, batch=2)(x)
        accel.set_device("cpu")
        ref = TractSegNet(path)(x)
    return float(np.abs(gpu - ref).max()) < 1e-3


STEPS = (("Gibbs removal", _gibbs), ("eddy / motion", _eddy), ("NODDI", _noddi),
         ("ACT tracking", _act), ("TractSeg network", _tractseg))


def run(log=print) -> dict:
    """{step: True / False / None (not applicable)}; empty if no GPU is selected."""
    if not accel.gpu_enabled():
        log(f"no GPU selected ({accel.describe()}): nothing to test")
        return {}
    saved = accel._override
    device = accel.describe()
    results = {}
    for name, fn in STEPS:
        t = time.time()
        accel.set_device(saved)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", RuntimeWarning)   # a CPU fallback counts as a failure
                ok = fn()
            msg = "ok" if ok else ("skipped" if ok is None else "WRONG RESULT")
        except Exception as exc:  # noqa: BLE001
            ok, msg = False, f"FAILED: {type(exc).__name__}: {exc}"
        finally:
            accel.set_device(saved)
        results[name] = ok
        log(f"  {name:<18} {msg}  ({time.time() - t:.1f} s on {device})")
    return results


def main(argv=None) -> int:
    log = print
    log(f"GPU self-test on {accel.describe()}")
    res = run(log)
    bad = [k for k, v in res.items() if v is False]
    if bad:
        log("GPU self-test: these steps failed on the GPU and will run on the CPU instead: " + ", ".join(bad))
        return 1
    log("GPU self-test passed" if res else "GPU self-test: no GPU in use")
    return 0


if __name__ == "__main__":
    sys.exit(main())

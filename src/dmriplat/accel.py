"""Compute device selection: Apple GPU (Metal), NVIDIA GPU (CUDA) or CPU.

The heavy, data-parallel steps (Gibbs de-ringing, eddy/motion registration and resampling,
NODDI fitting, probabilistic ACT tracking, TractSeg inference) have a PyTorch implementation
that runs on a GPU when one is available, and the original NumPy/SciPy implementation
otherwise. Both give the same results within float32 precision (checked by the test suite);
random-sampling steps (tractography) give statistically equivalent, not identical, streamlines.
CSD stays on the CPU (exact non-negative least squares) and so does MP-PCA denoising
(Apple GPUs have no eigendecomposition).

Choose with the environment variable ``DMRIPLAT_DEVICE`` or the ``--device`` option:

* ``auto`` (default): Metal on Apple Silicon, CUDA on an NVIDIA GPU, otherwise the CPU (NumPy)
* ``mps`` / ``cuda``: that GPU (error if unavailable)
* ``cpu``: the NumPy/SciPy code (the reference implementation)
* ``torch-cpu``: the PyTorch code on the CPU (used to test the GPU code without a GPU)

PyTorch is optional: without it everything runs on the CPU as before.
"""

from __future__ import annotations

import os
from functools import lru_cache

CHOICES = ("auto", "cpu", "mps", "cuda", "torch-cpu")
_override: str | None = None
_threads: int | None = None


def set_threads(n: int | None) -> None:
    """CPU cores this process may use (None = ``DMRIPLAT_THREADS`` or all cores)."""
    global _threads
    if n is not None and int(n) < 1:
        raise ValueError("threads must be ≥ 1")
    _threads = None if n is None else int(n)
    _apply_torch_threads()


def n_workers() -> int:
    """CPU cores to use: ``--threads``, else ``DMRIPLAT_THREADS``, else every core. Every
    parallel step (CSD, denoising, Gibbs, tracking, AutoTrack, …) takes its worker count here,
    so one setting controls the whole run; ``dmri-batch`` splits the cores between subjects."""
    if _threads:
        return _threads
    env = os.environ.get("DMRIPLAT_THREADS", "").strip()
    if env:
        try:
            return max(1, int(env))
        except ValueError:
            pass
    return max(1, os.cpu_count() or 1)


def _apply_torch_threads():
    import sys
    if "torch" in sys.modules:   # only if PyTorch is in use; never import it just for this
        try:
            sys.modules["torch"].set_num_threads(n_workers())
        except Exception:
            pass


def set_device(name: str | None) -> None:
    """Select the device for this process (``None`` = back to ``DMRIPLAT_DEVICE``/auto)."""
    global _override
    if name is not None and name not in CHOICES:
        raise ValueError(f"device must be one of {', '.join(CHOICES)}")
    _override = name
    device.cache_clear()


def _torch():
    try:
        import torch  # noqa: F401
        return torch
    except Exception:  # not installed, or a broken install: fall back to NumPy
        return None


def _works(torch, name) -> bool:
    """A small FFT, solve and grid_sample on the device: a broken driver falls back to the CPU."""
    try:
        d = torch.device(name)
        x = torch.randn(8, 16, device=d)
        torch.fft.irfft(torch.fft.rfft(x, dim=-1), n=16, dim=-1)
        torch.linalg.solve(torch.eye(4, device=d) * 2, torch.ones(4, 1, device=d))
        torch.nn.functional.grid_sample(torch.ones(1, 1, 2, 2, 2, device=d), torch.zeros(1, 1, 1, 1, 3, device=d),
                                        align_corners=True)
        return True
    except Exception:
        return False


@lru_cache(maxsize=1)
def device():
    """The torch.device to use, or None for the NumPy/SciPy path."""
    want = (_override or os.environ.get("DMRIPLAT_DEVICE") or "auto").lower()
    if want not in CHOICES:
        raise ValueError(f"DMRIPLAT_DEVICE must be one of {', '.join(CHOICES)}, not {want!r}")
    if want == "cpu":
        return None
    torch = _torch()
    if torch is None:
        if want == "auto":
            return None
        raise RuntimeError(f"device {want!r} needs PyTorch (pip install torch)")
    _apply_torch_threads()
    if want == "torch-cpu":
        return torch.device("cpu")
    if want in ("auto", "mps") and getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        # PYTORCH_ENABLE_MPS_FALLBACK is set in dmriplat/__init__.py, before torch is imported
        if _works(torch, "mps") or want == "mps":
            return torch.device("mps")
    if want in ("auto", "cuda") and torch.cuda.is_available():
        if _works(torch, "cuda") or want == "cuda":
            return torch.device("cuda")
    if want == "auto":
        return None
    raise RuntimeError(f"device {want!r} is not available on this computer")


def gpu_enabled() -> bool:
    return device() is not None


def describe() -> str:
    d = device()
    if d is None:
        return "CPU (NumPy)"
    if d.type == "mps":
        return "Apple GPU (Metal)"
    if d.type == "cuda":
        import torch
        return f"NVIDIA GPU ({torch.cuda.get_device_name(d)})"
    return "CPU (PyTorch)"


# Core ML: the ML Program format keeps float32 arithmetic (the older format may run float16 on
# the Neural Engine); CPU + GPU only, so results match the CPU path to float32 rounding.
_COREML = ("CoreMLExecutionProvider", {"ModelFormat": "MLProgram", "MLComputeUnits": "CPUAndGPU"})


def onnx_providers() -> list:
    """ONNX Runtime execution providers in order of preference for the selected device."""
    try:
        import onnxruntime as ort
        avail = set(ort.get_available_providers())
    except Exception:
        return ["CPUExecutionProvider"]
    want = (_override or os.environ.get("DMRIPLAT_DEVICE") or "auto").lower()
    order = []
    if want in ("auto", "mps") and "CoreMLExecutionProvider" in avail:
        order.append(_COREML)
    if want in ("auto", "cuda") and "CUDAExecutionProvider" in avail:
        order.append("CUDAExecutionProvider")
    return order + ["CPUExecutionProvider"]


def onnx_session(path, options=None):
    """An ONNX Runtime session on the preferred provider, falling back to the CPU if the GPU
    provider cannot load this model (older ONNX Runtime, unsupported operators)."""
    import onnxruntime as ort
    providers = onnx_providers()
    if len(providers) > 1:
        try:
            return ort.InferenceSession(str(path), options, providers=providers)
        except Exception:
            pass
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def gpu_fallback(fn):
    """Run ``fn`` on the selected GPU; if it fails there, warn and run it again on the CPU
    (NumPy) so a GPU problem costs time, not the whole pipeline run."""
    import functools
    import warnings

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        global _override
        if not gpu_enabled():
            return fn(*args, **kwargs)
        try:
            return fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - any GPU failure falls back
            warnings.warn(f"{fn.__module__}.{fn.__name__} failed on {describe()} "
                          f"({type(exc).__name__}: {exc}); running it on the CPU instead. "
                          "Please report this.", RuntimeWarning, stacklevel=2)
            saved = _override
            set_device("cpu")
            try:
                return fn(*args, **kwargs)
            finally:
                set_device(saved)
    return wrapper


def available_memory_gb() -> float:
    """Memory that can be used now without swapping (GB): psutil, else /proc/meminfo, else
    macOS vm_stat (free + inactive + purgeable + speculative pages), else 4."""
    try:
        import psutil
        return psutil.virtual_memory().available / 1e9
    except Exception:
        pass
    try:
        for line in open("/proc/meminfo", encoding="utf-8"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024 / 1e9
    except OSError:
        pass
    try:
        import re
        import subprocess
        out = subprocess.check_output(["vm_stat"], text=True, encoding="utf-8", errors="replace")
        page = int(re.search(r"page size of (\d+)", out).group(1))
        pages = sum(int(re.search(rf"{k}:\s+(\d+)", out).group(1)) for k in
                    ("Pages free", "Pages inactive", "Pages purgeable", "Pages speculative") if re.search(k, out))
        return pages * page / 1e9
    except Exception:
        return 4.0


def total_memory_gb() -> float:
    try:
        import psutil
        return psutil.virtual_memory().total / 1e9
    except Exception:
        return 16.0


def workers_for(gb_per_worker: float, reserve_gb: float | None = None) -> int:
    """Workers for a parallel step: the core budget (``n_workers``), but no more than fit in the
    memory free right now at ``gb_per_worker`` each, keeping a reserve (default the larger of
    1.5 GB and 10% of RAM), so a step never pushes the computer into swap (four subjects in
    AutoTrack once reached 56 GB of swap on a 32 GB Mac)."""
    if reserve_gb is None:
        reserve_gb = max(1.5, 0.10 * total_memory_gb())
    fit = int(max(0.0, available_memory_gb() - reserve_gb) // max(gb_per_worker, 0.05))
    return max(1, min(n_workers(), fit))


def process_pool(workers: int, initializer=None, initargs=()):
    """A process pool that starts workers the macOS way ("spawn": a fresh interpreter, no
    inherited threads or GPU state) on every system, so what is tested here is what runs on a
    Mac. Workers use one BLAS thread each (the pool itself provides the parallelism)."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    return ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"),
                               initializer=_pool_init, initargs=(initializer, initargs))


def _pool_init(initializer, initargs):
    os.environ["DMRIPLAT_THREADS"] = "1"
    os.environ["DMRIPLAT_DEVICE"] = "cpu"      # workers never touch the GPU
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except Exception:
        pass
    if initializer is not None:
        initializer(*initargs)


def as_tensor(a, dtype=None):
    """NumPy array → float32 tensor on the selected device."""
    import numpy as np
    import torch
    return torch.as_tensor(np.ascontiguousarray(a), dtype=dtype or torch.float32, device=device())


def to_numpy(t):
    return t.detach().to("cpu").numpy()


_KERNELS = []


def kernels():
    """The optional compiled kernels (``dmriplat_kernels``, Rust), or None. Set
    DMRIPLAT_NO_RUST=1 to use the NumPy code instead."""
    if not _KERNELS:
        mod = None
        if os.environ.get("DMRIPLAT_NO_RUST", "") not in ("1", "true", "yes"):
            try:
                import dmriplat_kernels as mod  # noqa: F811
            except ImportError:
                mod = None
        _KERNELS.append(mod)
    return _KERNELS[0]

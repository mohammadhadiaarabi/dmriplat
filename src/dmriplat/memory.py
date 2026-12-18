"""Peak memory of a run, per step, including the helper processes a step starts.

The operating system's own peak counters cover one process only and differ between systems
(ru_maxrss on Linux/macOS, peak_wset on Windows), while some steps run part of their work in
helper processes (CSD, the GPU self-test). So a background thread samples the resident memory of
this process and all its children every `interval` seconds (psutil, the same on every system) and
keeps the maximum for the current step. Short spikes between two samples can be missed: values
are a close lower bound, good for "will this fit in 8 GB?", not exact accounting.

    mem = PeakMemory()
    with mem.step("eddy"):
        ...
    mem.peaks_gb   # {"eddy": 3.41, ...}
"""

from __future__ import annotations

import threading
from contextlib import contextmanager

import psutil


def _rss_tree(proc: psutil.Process) -> int:
    total = 0
    try:
        total = proc.memory_info().rss
        for c in proc.children(recursive=True):
            try:
                total += c.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass
    return total


def system_memory_gb() -> float:
    return round(psutil.virtual_memory().total / 1e9, 1)


class PeakMemory:
    def __init__(self, interval: float = 0.5):
        self.interval = interval
        self.peaks_gb: dict[str, float] = {}
        self._proc = psutil.Process()
        self._current = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="dmriplat-memory", daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop.wait(self.interval):
            self.sample()

    def sample(self) -> int:
        v = _rss_tree(self._proc)
        with self._lock:
            self._current = max(self._current, v)
        return v

    @contextmanager
    def step(self, name: str):
        with self._lock:
            self._current = 0
        self.sample()
        try:
            yield
        finally:
            self.sample()
            with self._lock:
                self.peaks_gb[name] = round(self._current / 1e9, 2)

    @property
    def peak_gb(self) -> float:
        return max(self.peaks_gb.values(), default=0.0)

    def stop(self):
        self._stop.set()

"""Read PyTorch checkpoints (legacy and zip formats) into numpy, without PyTorch.

Checkpoints are Python pickles, which can run arbitrary code when loaded normally.
This reader uses a restricted unpickler that only knows how to rebuild tensors and
ordered dictionaries; any other object in the file is refused.
"""

from __future__ import annotations

import collections
import io
import pickle
import struct
import zipfile
from pathlib import Path

import numpy as np

_LEGACY_MAGIC = 0x1950A86A20F9469CFC6C

_DTYPES = {
    "FloatStorage": np.float32, "DoubleStorage": np.float64, "HalfStorage": np.float16,
    "LongStorage": np.int64, "IntStorage": np.int32, "ShortStorage": np.int16,
    "CharStorage": np.int8, "ByteStorage": np.uint8, "BoolStorage": np.bool_,
}


class _StorageType:
    def __init__(self, name):
        self.name = name
        self.dtype = _DTYPES[name]


class _Storage:
    def __init__(self, dtype, key):
        self.dtype, self.key, self.array = dtype, key, None


def _rebuild_tensor(storage, offset, size, stride, *_, **__):
    return ("tensor", storage, int(offset), tuple(size), tuple(stride))


class _Restricted(pickle.Unpickler):
    def __init__(self, f, storages):
        super().__init__(f)
        self._storages = storages

    def find_class(self, module, name):
        if module == "collections" and name == "OrderedDict":
            return collections.OrderedDict
        if module == "torch._utils" and name in ("_rebuild_tensor_v2", "_rebuild_tensor"):
            return _rebuild_tensor
        if module == "torch" and name in _DTYPES:
            return _StorageType(name)
        raise pickle.UnpicklingError(f"refusing to load {module}.{name} from a checkpoint")

    def persistent_load(self, pid):
        # legacy: ('storage', storage_type, key, location, size, [view_metadata])
        # zip:    ('storage', storage_type, key, location, numel)
        if not (isinstance(pid, tuple) and pid and pid[0] == "storage"):
            raise pickle.UnpicklingError("unexpected persistent id")
        stype, key = pid[1], str(pid[2])
        if key not in self._storages:
            self._storages[key] = _Storage(stype.dtype, key)
        return self._storages[key]


def _materialise(obj):
    if isinstance(obj, tuple) and obj and obj[0] == "tensor":
        _, storage, offset, size, stride = obj
        arr = storage.array
        itemsize = arr.dtype.itemsize
        view = np.lib.stride_tricks.as_strided(arr[offset:], shape=size,
                                               strides=[s * itemsize for s in stride])
        return np.array(view)  # own copy, contiguous
    if isinstance(obj, dict):
        return collections.OrderedDict((k, _materialise(v)) for k, v in obj.items())
    return obj


def load_checkpoint(path: str | Path) -> "collections.OrderedDict[str, np.ndarray]":
    """Return the checkpoint's state dict as numpy arrays."""
    path = Path(path)
    storages: dict = {}
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            names = z.namelist()
            root = names[0].split("/")[0]
            obj = _Restricted(io.BytesIO(z.read(f"{root}/data.pkl")), storages).load()
            for key, st in storages.items():
                raw = z.read(f"{root}/data/{key}")
                st.array = np.frombuffer(raw, dtype=st.dtype).copy()
        return _materialise(obj)

    with open(path, "rb") as f:
        def plain():
            return _PlainSafe(f).load()
        if plain() != _LEGACY_MAGIC:
            raise ValueError(f"{path.name} is not a PyTorch checkpoint")
        plain()  # protocol version
        plain()  # system info (endianness, type sizes)
        obj = _Restricted(f, storages).load()
        keys = plain()
        for key in keys:
            st = storages[str(key)]
            (n,) = struct.unpack("<q", f.read(8))
            st.array = np.frombuffer(f.read(n * np.dtype(st.dtype).itemsize), dtype=st.dtype).copy()
    return _materialise(obj)


class _PlainSafe(pickle.Unpickler):
    """For the small header records of the legacy format: plain data only."""

    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"refusing to load {module}.{name}")

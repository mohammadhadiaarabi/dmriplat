"""Read DSI Studio tractography atlases (.tt.gz) into world (RAS+ mm) streamlines.

Format, determined from the files themselves (no DSI Studio code used): a gzip-compressed
MATLAB v4 container with variables ``dimension`` (int32 ×3), ``voxel_size``, ``trans_to_mni``
(4×4, row-major: voxel index → MNI mm), optionally ``cluster`` (one tract label per
streamline) and ``color``, and ``track``: a byte stream where each streamline is
    uint32 n  (number of coordinate values = 3 × points)
    int32 x₀, y₀, z₀           (first point, in 1/32 voxel)
    int8 Δ × (n − 3)           (successive differences, 1/32 voxel)
Checked on DSI Studio's neonate atlas: exactly 10 403 streamlines, every byte consumed,
all points inside the volume, 0.5-voxel steps.

Tract names come from the companion ``<file>.txt`` (one name per line, in label order).
Because ``trans_to_mni`` maps DSI Studio's voxel axes (which are flipped relative to RAS)
straight to MNI millimetres, the streamlines returned here are in the same world frame as
every other dmriplat output — no DSI Studio coordinate convention leaks out.
"""

from __future__ import annotations

import gzip
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_DTYPES = {0: "<f8", 1: "<f4", 2: "<i4", 3: "<i2", 4: "<u2", 5: "u1"}


def read_mat4(raw: bytes) -> dict:
    out, off = {}, 0
    while off + 20 <= len(raw):
        t, m, n, imag, nl = struct.unpack("<5i", raw[off:off + 20])
        name = raw[off + 20:off + 20 + nl - 1].decode("latin-1")
        dt = np.dtype(_DTYPES[(t // 10) % 10])
        off += 20 + nl
        size = m * n * dt.itemsize * (2 if imag else 1)
        out[name] = np.frombuffer(raw[off:off + m * n * dt.itemsize], dt).copy()
        off += size
    return out


def write_mat4(variables: dict) -> bytes:
    codes = {np.dtype("<f8"): 0, np.dtype("<f4"): 1, np.dtype("<i4"): 2, np.dtype("<i2"): 3,
             np.dtype("<u2"): 4, np.dtype("u1"): 5}
    buf = bytearray()
    for name, arr in variables.items():
        a = np.ascontiguousarray(arr).reshape(-1)
        p = codes[a.dtype.newbyteorder("<") if a.dtype.itemsize > 1 else a.dtype]
        nm = name.encode() + b"\0"
        buf += struct.pack("<5i", p * 10 + (0 if p < 5 else 0), 1, a.size, 0, len(nm)) + nm + a.tobytes()
    return bytes(buf)


def decode_tracks(track_bytes: bytes) -> list:
    out, p = [], 0
    b = track_bytes
    while p + 16 <= len(b):
        n = struct.unpack("<I", b[p:p + 4])[0]
        p += 4
        x0 = np.frombuffer(b[p:p + 12], "<i4").astype(np.int64)
        p += 12
        d = np.frombuffer(b[p:p + n - 3], "i1").astype(np.int64).reshape(-1, 3)
        p += n - 3
        out.append(np.vstack([x0, x0 + np.cumsum(d, 0)]) / 32.0)
    if p != len(b):
        raise ValueError("track stream not fully consumed: not a DSI Studio .tt file?")
    return out


def encode_tracks(tracks_vox: list) -> bytes:
    """Inverse of decode_tracks (for tests and export); points in voxel units."""
    buf = bytearray()
    for t in tracks_vox:
        q = np.rint(np.asarray(t) * 32).astype(np.int64)
        d = np.diff(q, axis=0)
        if np.abs(d).max(initial=0) > 127:
            raise ValueError("step too large for the .tt encoding (> 4 voxels)")
        buf += struct.pack("<I", 3 * len(q)) + q[0].astype("<i4").tobytes() + d.astype("i1").tobytes()
    return bytes(buf)


@dataclass
class TractAtlas:
    streamlines: list          # world (MNI) mm, (n_i, 3)
    labels: np.ndarray         # tract index per streamline
    names: list
    affine: np.ndarray         # voxel → MNI mm
    dimension: tuple

    def tract(self, key) -> list:
        i = self.index(key)
        return [s for s, lab in zip(self.streamlines, self.labels) if lab == i]

    def index(self, key) -> int:
        if isinstance(key, (int, np.integer)):
            return int(key)
        exact = [i for i, n in enumerate(self.names) if n.lower() == str(key).lower()]
        if exact:
            return exact[0]
        part = [i for i, n in enumerate(self.names) if str(key).lower() in n.lower()]
        if len(part) == 1:
            return part[0]
        raise KeyError(f"tract {key!r}: {'ambiguous' if part else 'not found'}"
                       + (f" ({', '.join(self.names[i] for i in part[:6])}…)" if part else ""))

    def select(self, query: str | None) -> list:
        """Indices for a comma list of names or partial names (case-insensitive); None = all."""
        if not query:
            return list(range(len(self.names)))
        out = []
        for q in query.split(","):
            q = q.strip().lower()
            out += [i for i, n in enumerate(self.names) if q in n.lower() and i not in out]
        return out


def read_tt(path, names_path=None) -> TractAtlas:
    path = Path(path)
    raw = gzip.open(path).read() if path.suffix == ".gz" else path.read_bytes()
    v = read_mat4(raw)
    aff = v["trans_to_mni"].astype(float).reshape(4, 4)
    tracks = decode_tracks(v["track"].tobytes())
    labels = v.get("cluster", np.zeros(len(tracks), int)).astype(int)
    if len(labels) != len(tracks):
        raise ValueError(f"{path.name}: {len(labels)} labels for {len(tracks)} streamlines")
    world = [t @ aff[:3, :3].T + aff[:3, 3] for t in tracks]
    np_ = Path(names_path) if names_path else Path(str(path) + ".txt")
    if np_.exists():
        names = [ln.strip().split("\t")[-1] for ln in np_.read_text(encoding="utf-8").splitlines() if ln.strip()]
    else:
        names = [f"tract_{i}" for i in range(labels.max() + 1)]
    return TractAtlas(world, labels, names, aff, tuple(int(x) for x in v["dimension"]))

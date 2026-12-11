"""Gibbs ringing removal by local subvoxel shifts.

Method: Kellner E, Dhital B, Kiselev VG, Reisert M. "Gibbs-ringing artifact removal
based on local subvoxel-shifts." Magn Reson Med 76:1574-1581 (2016).

Ringing comes from sampling a truncated-k-space (sinc-convolved) image at points
where the sinc oscillates. Re-sampling each line at a slightly shifted grid can land
on the sinc's zero crossings, where ringing vanishes. For each voxel, the shift that
minimises the local total variation is chosen and the value interpolated back.
In 2D, the image is split by smooth k-space weights into a part ringing mainly along
x and a part ringing mainly along y; each is corrected along its own axis.

Must run on unprocessed data in the acquisition grid (before any motion correction or
interpolation), slice by slice in the acquired in-plane axes. Written from the paper.
"""

from __future__ import annotations

from ..accel import gpu_fallback
import numpy as np

N_SHIFTS = 20  # shifts per half-voxel; total 2*N_SHIFTS+1 shifts in [-0.5, 0.5]
MIN_W, MAX_W = 1, 3  # total-variation neighbourhood (voxels) on each side


def unring_lines(lines: np.ndarray, n_shifts: int = N_SHIFTS, min_w: int = MIN_W,
                 max_w: int = MAX_W, chunk: int = 1024) -> np.ndarray:
    """Remove ringing along the last axis of a (L, n) array of real 1D signals."""
    lines = np.asarray(lines, dtype=np.float64)
    if len(lines) > chunk:  # bound memory: work holds ~5 arrays of (2*n_shifts+1, chunk, n)
        from concurrent.futures import ThreadPoolExecutor
        import os
        parts = [lines[i:i + chunk] for i in range(0, len(lines), chunk)]
        from ..accel import n_workers
        with ThreadPoolExecutor(max_workers=n_workers()) as pool:
            done = pool.map(lambda p: unring_lines(p, n_shifts, min_w, max_w, chunk), parts)
            return np.concatenate(list(done))
    n = lines.shape[-1]
    shifts = np.arange(-n_shifts, n_shifts + 1) / (2.0 * n_shifts)  # (S,)
    freq = np.fft.rfftfreq(n)
    spec = np.fft.rfft(lines, axis=-1)
    phase = np.exp(2j * np.pi * freq[None, :] * shifts[:, None])  # (S, n//2+1)
    # shifted[s, l, x] = signal of line l sampled at position x + shift_s
    # (irfft keeps only the real part of an even-length Nyquist term, as a real signal must)
    shifted = np.fft.irfft(spec[None, :, :] * phase[:, None, :], n=n, axis=-1)  # (S, L, n)

    diff = np.abs(np.diff(shifted, axis=-1, append=shifted[..., :1]))  # |u(x+1) - u(x)|, circular
    tv_r = np.zeros_like(shifted)
    tv_l = np.zeros_like(shifted)
    for t in range(min_w, max_w + 1):
        tv_r += np.roll(diff, -t, axis=-1)  # |u(x+t+1) - u(x+t)|
        tv_l += np.roll(diff, t + 1, axis=-1)  # |u(x-t) - u(x-t-1)|
    tv = np.minimum(tv_r, tv_l)  # (S, L, n)
    best = np.argmin(tv, axis=0)  # (L, n) index of best shift per voxel
    s = shifts[best]  # (L, n)
    li, xi = np.indices(best.shape)
    u0 = shifted[best, li, xi]
    # value at position x lies at index x - s on the shifted grid: interpolate linearly
    u_left = shifted[best, li, (xi - 1) % n]
    u_right = shifted[best, li, (xi + 1) % n]
    return np.where(s > 0, (1 - s) * u0 + s * u_left, (1 + s) * u0 - s * u_right)


def _unring_lines_torch(lines, n_shifts: int = N_SHIFTS, min_w: int = MIN_W, max_w: int = MAX_W,
                        chunk: int = 4096):
    """GPU version of :func:`unring_lines` (same algorithm, float32); ``lines`` is a tensor."""
    import torch
    out = torch.empty_like(lines)
    n = lines.shape[-1]
    dev = lines.device
    shifts = torch.arange(-n_shifts, n_shifts + 1, device=dev, dtype=torch.float32) / (2.0 * n_shifts)
    freq = torch.fft.rfftfreq(n, device=dev)
    ang = 2 * torch.pi * freq[None, :] * shifts[:, None]
    phase = torch.complex(torch.cos(ang), torch.sin(ang))                      # (S, n//2+1)
    for st in range(0, len(lines), chunk):
        part = lines[st:st + chunk]
        spec = torch.fft.rfft(part, dim=-1)
        shifted = torch.fft.irfft(spec[None] * phase[:, None, :], n=n, dim=-1)  # (S, L, n)
        diff = torch.abs(torch.roll(shifted, -1, dims=-1) - shifted)
        tv_r = torch.zeros_like(shifted)
        tv_l = torch.zeros_like(shifted)
        for t in range(min_w, max_w + 1):
            tv_r += torch.roll(diff, -t, dims=-1)
            tv_l += torch.roll(diff, t + 1, dims=-1)
        best = torch.argmin(torch.minimum(tv_r, tv_l), dim=0)                    # (L, n)
        s = shifts[best]
        pick = lambda off: torch.gather(torch.roll(shifted, off, dims=-1), 0, best[None])[0]  # noqa: E731
        u0, u_left, u_right = pick(0), pick(1), pick(-1)
        out[st:st + chunk] = torch.where(s > 0, (1 - s) * u0 + s * u_left, (1 + s) * u0 - s * u_right)
    return out


def _unring_2d_torch(images: np.ndarray, **kw) -> np.ndarray:
    import torch
    from ..accel import as_tensor, to_numpy
    x = as_tensor(images)
    nx, ny = x.shape[-2:]
    dev = x.device
    kx = 2 * torch.pi * torch.fft.fftfreq(nx, device=dev)[:, None]
    ky = 2 * torch.pi * torch.fft.fftfreq(ny, device=dev)[None, :]
    cx, cy = 1 + torch.cos(kx), 1 + torch.cos(ky)
    denom = cx + cy
    gx = torch.where(denom > 0, cy / torch.where(denom > 0, denom, torch.ones_like(denom)), torch.full_like(denom, 0.5))
    gy = 1 - gx
    spec = torch.fft.fft2(x, dim=(-2, -1))
    part_x = torch.fft.ifft2(spec * gx, dim=(-2, -1)).real
    part_y = torch.fft.ifft2(spec * gy, dim=(-2, -1)).real
    lead = x.shape[:-2]
    fx = _unring_lines_torch(part_x.transpose(-2, -1).reshape(-1, nx).contiguous(), **kw)
    fx = fx.reshape(*lead, ny, nx).transpose(-2, -1)
    fy = _unring_lines_torch(part_y.reshape(-1, ny).contiguous(), **kw).reshape(*lead, nx, ny)
    return to_numpy(fx + fy)


def unring_2d(images: np.ndarray, **kw) -> np.ndarray:
    """De-ring a stack of 2D images (..., nx, ny) in their own plane (GPU when available)."""
    from ..accel import gpu_enabled
    if gpu_enabled():
        return _unring_2d_torch(images, **kw).astype(np.float64)
    images = np.asarray(images, dtype=np.float64)
    nx, ny = images.shape[-2:]
    kx = 2 * np.pi * np.fft.fftfreq(nx)[:, None]
    ky = 2 * np.pi * np.fft.fftfreq(ny)[None, :]
    cx, cy = 1 + np.cos(kx), 1 + np.cos(ky)
    denom = cx + cy
    with np.errstate(invalid="ignore", divide="ignore"):
        gx = np.where(denom > 0, cy / denom, 0.5)  # part whose ringing runs along x
    gy = 1 - gx
    spec = np.fft.fft2(images, axes=(-2, -1))
    part_x = np.fft.ifft2(spec * gx, axes=(-2, -1)).real
    part_y = np.fft.ifft2(spec * gy, axes=(-2, -1)).real
    lead = images.shape[:-2]
    fx = unring_lines(np.moveaxis(part_x, -2, -1).reshape(-1, nx), **kw)
    fx = np.moveaxis(fx.reshape(lead + (ny, nx)), -1, -2)
    fy = unring_lines(part_y.reshape(-1, ny), **kw).reshape(lead + (nx, ny))
    return fx + fy


@gpu_fallback
def degibbs(data: np.ndarray, slice_axis: int = 2, progress=None, **kw) -> np.ndarray:
    """De-ring a 3D image or 4D series slice by slice, in the plane normal to slice_axis."""
    data = np.asarray(data)
    vol4 = data if data.ndim == 4 else data[..., None]
    if slice_axis not in (0, 1, 2):
        raise ValueError("slice_axis must be 0, 1 or 2")
    out = np.empty(vol4.shape, np.float32)
    for v in range(vol4.shape[3]):
        vol = np.moveaxis(vol4[..., v], slice_axis, 0)  # (slices, a, b)
        res = unring_2d(vol, **kw)
        out[..., v] = np.moveaxis(res, 0, slice_axis)
        if progress:
            progress(v + 1, vol4.shape[3])
    return out if data.ndim == 4 else out[..., 0]

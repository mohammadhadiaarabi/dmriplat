"""Real even-order spherical harmonics in the MRtrix3 convention, and sphere utilities.

Convention (so that FOD images written here open unchanged in MRtrix3's mrview and work
with its commands): coefficient (l, m) is stored at index l(l+1)/2 + m for even l and
−l ≤ m ≤ l; with Y_l^m the orthonormal complex harmonic including the Condon–Shortley
phase,

    m > 0:  √2 · Re Y_l^m        m = 0:  Y_l^0        m < 0:  √2 · Im Y_l^|m|

and directions are expressed in the scanner/world frame (RAS+ mm axes), not voxel axes.
The convention was taken from the MRtrix3 documentation and checked against its source
(core/math/SH.h, core/math/legendre.h); the test suite compares against an independent
port of that recursion.

Rotationally symmetric kernels (response functions) are stored as their zonal
coefficients h_l (the m = 0 terms), one row per shell, as MRtrix response files are.
Convolution of an FOD f with such a kernel is, per coefficient,
    s_lm = √(4π / (2l + 1)) · h_l · f_lm
(Funk–Hecke theorem), which is what makes spherical deconvolution linear.
"""

from __future__ import annotations

import numpy as np
from scipy.special import eval_legendre, sph_harm_y


def n_coefs(lmax: int) -> int:
    return (lmax + 1) * (lmax + 2) // 2


def lmax_from_n(n: int) -> int:
    lmax = 0
    while n_coefs(lmax + 2) <= n:
        lmax += 2
    return lmax


def lm_index(lmax: int) -> tuple[np.ndarray, np.ndarray]:
    ls, ms = [], []
    for l in range(0, lmax + 1, 2):
        for m in range(-l, l + 1):
            ls.append(l)
            ms.append(m)
    return np.array(ls), np.array(ms)


def sh_basis(dirs: np.ndarray, lmax: int) -> np.ndarray:
    """(N, n_coefs) matrix: FOD amplitudes at unit vectors ``dirs`` = B @ coefficients."""
    d = np.asarray(dirs, float).reshape(-1, 3)
    d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
    theta = np.arccos(np.clip(d[:, 2], -1, 1))
    phi = np.arctan2(d[:, 1], d[:, 0])
    ls, ms = lm_index(lmax)
    out = np.empty((len(d), len(ls)))
    for c, (l, m) in enumerate(zip(ls, ms)):
        y = sph_harm_y(l, abs(m), theta, phi)
        out[:, c] = y.real if m == 0 else np.sqrt(2) * (y.real if m > 0 else y.imag)
    return out


def zonal_basis(cos_angle: np.ndarray, lmax: int) -> np.ndarray:
    """(N, lmax/2+1): value of a rotationally symmetric kernel = Z @ h, with h the zonal
    coefficients and cos_angle the cosine between direction and symmetry axis."""
    x = np.clip(np.asarray(cos_angle, float).reshape(-1), -1, 1)
    return np.stack([np.sqrt((2 * l + 1) / (4 * np.pi)) * eval_legendre(l, x)
                     for l in range(0, lmax + 1, 2)], axis=1)


def convolution_factors(lmax: int) -> np.ndarray:
    """√(4π/(2l+1)) for each coefficient (multiply by h_l to convolve)."""
    ls, _ = lm_index(lmax)
    return np.sqrt(4 * np.pi / (2 * ls + 1))


def delta_coefs(direction: np.ndarray, lmax: int) -> np.ndarray:
    """SH coefficients of a Dirac spike along ``direction`` (truncated at lmax): Y(direction)."""
    return sh_basis(np.asarray(direction, float)[None], lmax)[0]


def fibonacci_hemisphere(n: int) -> np.ndarray:
    """~n quasi-uniform unit vectors with z ≥ 0 (antipodal symmetry makes a hemisphere enough)."""
    m = 2 * n
    i = np.arange(m) + 0.5
    z = 1 - 2 * i / m
    r = np.sqrt(1 - z ** 2)
    phi = np.pi * (1 + 5 ** 0.5) * i
    v = np.stack([r * np.cos(phi), r * np.sin(phi), z], 1)
    return v[z >= 0]


def sphere_neighbours(dirs: np.ndarray, max_angle_deg: float) -> list[np.ndarray]:
    """Antipodally symmetric neighbour lists (|cos| ≥ cos(max_angle))."""
    c = np.abs(dirs @ dirs.T)
    np.fill_diagonal(c, 0)
    lim = np.cos(np.radians(max_angle_deg))
    return [np.flatnonzero(row >= lim) for row in c]

"""MP-PCA denoising.

Method: Veraart J, Novikov DS, Christiaens D, Ades-Aron B, Sijbers J, Fieremans E.
"Denoising of diffusion MRI using random matrix theory." NeuroImage 142:394-406 (2016).
Improved noise-level estimator ("exp2", default): Cordero-Grande L, Christiaens D,
Hutter J, Price AN, Hajnal JV. "Complex diffusion-weighted image estimation via matrix
recovery under general noise models." NeuroImage 200:391-404 (2019).

For every voxel, the signals of a small cubic neighbourhood form a matrix
(voxels × volumes). Pure noise produces singular values that follow the
Marchenko-Pastur distribution; components inside that distribution are discarded and
the centre voxel is rebuilt from the rest. The same fit yields a noise map (sigma).

Implementation written from the papers; the threshold loop was cross-checked against
MRtrix3's dwidenoise (MPL-2.0) for equivalence of conventions. Edges are handled by
mirroring the image, so every window has full size.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class DenoiseResult:
    data: np.ndarray  # denoised series, same shape as input
    sigma: np.ndarray  # noise standard deviation per voxel (0 outside mask)
    n_signal: np.ndarray  # number of signal components kept per voxel (-1 outside mask)
    extent: tuple


def default_extent(n_volumes: int) -> tuple:
    """Smallest odd cube whose voxel count is at least the number of volumes."""
    k = 3
    while k ** 3 < n_volumes:
        k += 2
    return (k, k, k)


def _mp_threshold(s: np.ndarray, q: int, estimator: str):
    """Vectorised Marchenko-Pastur cut-off.

    s: (B, r) eigenvalues of the r×r Gram matrix, ascending. q = larger matrix dimension.
    Returns (number of noise components, sigma²) per row.
    """
    b, r = s.shape
    lam = np.clip(s, 0, None) / q
    lam_r = lam[:, :1]
    p1 = np.arange(1, r + 1, dtype=float)  # candidate number of noise components
    clam = np.cumsum(lam, axis=1)
    if estimator == "exp1":
        gam = p1 / q
    elif estimator == "exp2":
        gam = p1 / (q - (r - p1))
    else:
        raise ValueError("estimator must be 'exp1' or 'exp2'")
    sigsq1 = clam / p1  # mean of the eigenvalues assumed to be noise
    sigsq2 = (lam - lam_r) / (4.0 * np.sqrt(gam))  # MP width estimate from their range
    noise_like = sigsq2 < sigsq1
    any_noise = noise_like.any(axis=1)
    last = r - 1 - np.argmax(noise_like[:, ::-1], axis=1)  # largest p satisfying the test
    n_noise = np.where(any_noise, last + 1, 0)
    sigma2 = np.where(any_noise, sigsq1[np.arange(b), last], 0.0)
    return n_noise, sigma2


def mppca(data: np.ndarray, mask: np.ndarray | None = None, extent: tuple | None = None,
          estimator: str = "exp2", batch: int = 512, progress=None) -> DenoiseResult:
    """Denoise a 4D series (X, Y, Z, N). Voxels outside ``mask`` are returned unchanged."""
    if data.ndim != 4:
        raise ValueError("MP-PCA needs a 4D series")
    nx, ny, nz, nvol = data.shape
    extent = tuple(extent or default_extent(nvol))
    if any(e % 2 == 0 or e < 1 for e in extent):
        raise ValueError("window extent must be odd")
    if any(e > s for e, s in zip(extent, data.shape[:3])):
        raise ValueError(f"window {extent} is larger than the image {data.shape[:3]}")
    half = np.array(extent) // 2
    m_vox = int(np.prod(extent))
    r, q = min(m_vox, nvol), max(m_vox, nvol)

    mask = np.ones(data.shape[:3], bool) if mask is None else mask.astype(bool)
    padded = np.pad(np.asarray(data, dtype=np.float32), [(h, h) for h in half] + [(0, 0)],
                    mode="reflect")
    offsets = np.stack(np.meshgrid(*[np.arange(e) for e in extent], indexing="ij"), -1).reshape(-1, 3)
    centre = m_vox // 2  # index of the centre voxel within the flattened window

    out = np.array(data, dtype=np.float32, copy=True)
    sigma = np.zeros(data.shape[:3], np.float32)
    nsig = np.full(data.shape[:3], -1, np.int16)
    coords = np.argwhere(mask)

    def work(start):
        c = coords[start:start + batch]
        idx = c[:, None, :] + offsets[None, :, :]  # window corner in padded = voxel index
        x = padded[idx[..., 0], idx[..., 1], idx[..., 2]].astype(np.float64)  # (B, M, N)
        xt = x.transpose(0, 2, 1)
        gram = xt @ x if m_vox >= nvol else x @ xt  # (B, r, r), float64 for small eigenvalues
        evals, evecs = np.linalg.eigh(gram)
        n_noise, sigma2 = _mp_threshold(evals, q, estimator)
        keep = (np.arange(r)[None, :] >= n_noise[:, None]).astype(np.float64)  # signal comps
        if m_vox >= nvol:  # project the centre voxel's signal onto signal eigenvectors
            proj = (x[:, centre:centre + 1, :] @ evecs) * keep[:, None, :]  # (B, 1, r)
            den = (proj @ evecs.transpose(0, 2, 1))[:, 0, :]
        else:  # rebuild the centre row of W_s W_sᵀ X
            w = evecs[:, centre:centre + 1, :] * keep[:, None, :]  # (B, 1, r)
            den = ((w @ evecs.transpose(0, 2, 1)) @ x)[:, 0, :]
        out[c[:, 0], c[:, 1], c[:, 2]] = den
        sigma[c[:, 0], c[:, 1], c[:, 2]] = np.sqrt(sigma2)
        nsig[c[:, 0], c[:, 1], c[:, 2]] = r - n_noise
        return len(c)

    # batches write to disjoint voxels; numpy releases the GIL in matmul/eigh
    from concurrent.futures import ThreadPoolExecutor
    import os
    done = 0
    from ..accel import n_workers
    with ThreadPoolExecutor(max_workers=n_workers()) as pool:
        for n in pool.map(work, range(0, len(coords), batch)):
            done += n
            if progress:
                progress(done, len(coords))
    return DenoiseResult(data=out, sigma=sigma, n_signal=nsig, extent=extent)

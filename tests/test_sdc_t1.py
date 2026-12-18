"""T1-registration distortion route (dmriplat.sdc_t1): recovery of a known displacement."""

import numpy as np
from scipy import ndimage

from dmriplat.sdc_t1 import invert_t1, register_along_pe


def _phantom(shape=(40, 44, 32), seed=0):
    rng = np.random.default_rng(seed)
    img = ndimage.gaussian_filter(rng.random(shape), 2.0)
    img = (img - img.min()) / np.ptp(img)
    zz, yy, xx = np.indices(shape)
    c = np.array(shape)[:, None, None, None] / 2
    r = np.sqrt(((np.stack([zz, yy, xx]) - c) / (c * 0.8)) ** 2).sum(0)
    brain = r < 1
    return img * brain + 0.05, brain


def _distort(img, d, axis=1):
    """distorted(x) such that distorted(x + d(x)) = img(x), approximately: sample img at x − d."""
    c = np.indices(img.shape).astype(float)
    c[axis] -= d
    return ndimage.map_coordinates(img, c, order=3, mode="nearest")


def test_recovers_known_shift_along_pe():
    fixed, brain = _phantom()
    zz, yy, xx = np.indices(fixed.shape)
    d_true = 2.0 * np.exp(-((zz - 20) ** 2 + (yy - 15) ** 2 + (xx - 16) ** 2) / (2 * 8.0 ** 2))  # ≤ 2 voxels
    moving = _distort(fixed, d_true)
    mask = ndimage.binary_dilation(brain, iterations=2)
    d, hist = register_along_pe(fixed, moving, 1, (2.0, 2.0, 2.0), mask,
                                levels=((2.0, 40, 1), (1.0, 30, 1), (0.0, 15, 1)))
    inner = ndimage.binary_erosion(brain, iterations=3)
    err_before = np.sqrt((d_true[inner] ** 2).mean())
    err_after = np.sqrt(((d - d_true)[inner] ** 2).mean())
    assert err_after < 0.5 * err_before
    assert np.corrcoef(d[inner], d_true[inner])[0, 1] > 0.8
    assert hist[-1]["local_cc"] > hist[0]["local_cc"] - 0.5  # history is filled


def test_invert_t1_flips_contrast_inside_mask():
    t1 = np.zeros((10, 10, 10))
    t1[2:8, 2:8, 2:8] = 100.0   # "white matter"
    t1[4:6, 4:6, 4:6] = 20.0    # "CSF"
    mask = t1 > 0
    inv = invert_t1(t1, mask)
    assert inv[5, 5, 5] > inv[3, 3, 3]          # CSF now brighter than white matter
    assert np.all(inv[~mask] == 0)

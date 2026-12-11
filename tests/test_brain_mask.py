import numpy as np
from dmriplat.gradcheck import brain_mask, brain_mask_full


def test_full_mask_keeps_dark_posterior_fossa():
    # a "brain" ellipsoid whose lower part is half as bright (coil falloff), in noise
    rng = np.random.default_rng(0)
    z, y, x = np.mgrid[:48, :48, :48]
    brain = ((x - 24) / 18) ** 2 + ((y - 24) / 20) ** 2 + ((z - 26) / 18) ** 2 < 1
    gain = np.where(z < 16, 0.45, 1.0)
    img = np.where(brain, 100 * gain, 3) + rng.normal(0, 2, brain.shape)
    low = brain & (z < 16)
    plain, full = brain_mask(img), brain_mask_full(img)
    assert (plain & low).sum() < 0.5 * low.sum()          # the plain Otsu mask loses most of it
    assert (full & low).sum() > 0.9 * low.sum()           # the new one keeps it
    assert (full & ~brain).sum() < 0.05 * brain.sum()     # without spilling into the background

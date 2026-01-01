"""Random controls that move a model the way real differences between people do (CPU).

Isotropic noise is a poor control: it hits a few high-variance channels and breaks fluency on one of our models. Here a control is a
random mixture of differences between respondents' states. Each respondent is one person's public IPIP-NEO-120 answers (Johnson, 2014),
read by the model as text. Every named direction in the study is projected out, so the control carries none of them.

Data: the 3,000 respondents' answers are public at https://osf.io/tbmh5/ ; data/ holds only item positions.
"""
import numpy as np

from frozen_planes import orthonormalize, unit

PAIRS = 1500


def respondent_mixture(states, rng, basis=None):
    """states: (3000, hidden), one row per respondent. basis: named directions to remove, (k, hidden). Returns an unnormalized vector."""
    perm = rng.permutation(len(states))
    diffs = states[perm[:PAIRS]] - states[perm[PAIRS:2 * PAIRS]]
    v = diffs.T @ rng.standard_normal(PAIRS) / np.sqrt(PAIRS)
    if basis is not None:
        Q = np.linalg.qr(np.stack([unit(b) for b in basis]).T)[0]
        for _ in range(2):                               # twice, for rounding
            v = v - Q @ (Q.T @ v)
    return v


def two_controls(states, basis, seeds=(20261214, 20262214)):
    """The two random directions of Table 2. The second is also orthogonal to the first."""
    first = unit(respondent_mixture(states, np.random.default_rng(seeds[0]), basis))
    second = unit(respondent_mixture(states, np.random.default_rng(seeds[1]), np.concatenate([np.stack(list(basis)), first[None]])))
    return first, second


def random_plane(states, basis, seed=20261215):
    """The random dial of Figure 1: two mixtures from one generator, orthonormalized like the inventory planes."""
    rng = np.random.default_rng(seed)
    return orthonormalize(respondent_mixture(states, rng, basis), respondent_mixture(states, rng, basis))


def natural_variance_ratio(direction, states):
    """How much respondents vary along a direction, against an average direction (1.0)."""
    X = states - states.mean(0)
    return float(((X @ unit(direction)) ** 2).sum() / ((X ** 2).sum() / X.shape[1]))

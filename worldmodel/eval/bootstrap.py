"""Is model A really better than model B, or did we get lucky with the test episodes?

A paired bootstrap over episodes (Efron & Tibshirani, An Introduction to the Bootstrap, 1993). The test set
is one random draw of episodes. We can't draw more, so we imitate new draws by resampling the episodes we
have, with replacement, and watch how much the difference between the two models moves.

Whole episodes, because the windows of one episode overlap and are not independent. Paired, because an
episode that is hard for A is usually hard for B too; scoring both on the same draw cancels that.

This measures luck in the choice of episodes only. Luck in training needs more training seeds.
"""

from __future__ import annotations

import numpy as np


def paired_bootstrap(
    err_a: np.ndarray, err_b: np.ndarray, num_resamples: int = 2000, ci: float = 0.95, seed: int = 0
) -> dict[str, float]:
    """Confidence interval for median(err_a) - median(err_b).

    err_a, err_b: (E, W) errors in px at one horizon step: E episodes, W windows each. Entry [e, w] is the
                  same window for both models. No NaNs (missing objects are already capped).
    ci:           0.95 = keep the middle 95% of the resampled differences.
    seed:         the only source of randomness (np.random.default_rng).

    Returns plain floats:
        "diff": median(err_a) - median(err_b) on the real data, over all E * W windows. < 0: A is better.
        "lo", "hi": the ends of the interval. If it contains 0, a tie can't be ruled out.
    """

    rng = np.random.default_rng(seed)
    E, W = err_a.shape

    real_diff = np.median(err_a) - np.median(err_b)

    diffs = []
    for _ in range(num_resamples):
        indices = rng.integers(0, E, size=E)

        sample_diff = np.median(err_a[indices]) - np.median(err_b[indices])
        diffs.append(sample_diff)

    alpha = 1 - ci

    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])

    return {
        "diff": float(real_diff),
        "lo": float(lo),
        "hi": float(hi)
    }

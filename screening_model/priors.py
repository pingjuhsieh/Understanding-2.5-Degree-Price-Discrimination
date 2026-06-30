"""Built-in prior densities on the type interval."""

from __future__ import annotations

import numpy as np
from scipy.stats import beta as beta_dist


def uniform_prior(theta: np.ndarray, lower: float, upper: float, **_) -> np.ndarray:
    """Uniform density on [lower, upper]."""
    return np.ones_like(theta) / (upper - lower)


def beta_prior(
    theta: np.ndarray,
    lower: float,
    upper: float,
    a: float = 8.0,
    b: float = 2.0,
    **_,
) -> np.ndarray:
    """Beta(a, b) prior scaled to [lower, upper]."""
    x = (theta - lower) / (upper - lower)
    return beta_dist.pdf(x, a, b) / (upper - lower)

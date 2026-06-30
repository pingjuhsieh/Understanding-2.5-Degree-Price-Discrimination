"""Built-in signal likelihoods pi(s | theta)."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def gaussian_signal(s: np.ndarray, theta: np.ndarray, tau: float = 0.5, **_) -> np.ndarray:
    """pi(s|theta): s = theta + N(0, tau^2)."""
    return norm.pdf(s, loc=theta, scale=tau)


def binary_signal(s: np.ndarray, theta: np.ndarray, **_) -> np.ndarray:
    """pi(s|theta): P(s=1|theta)=theta, P(s=0|theta)=1-theta (types in [0, 1])."""
    return np.where(s == 1, theta, 1.0 - theta)

"""Numerical and economic settings for a model run."""

from __future__ import annotations

from dataclasses import dataclass, field

from .preferences import LinearQuadraticPreferences, Preferences


@dataclass
class ModelSettings:
    """
    Grid, signal noise, and default economic primitives.

    Parameters
    ----------
    k : Shorthand for the default quadratic cost c(q) = (k/2) q^2.
    tau : Noise scale in the built-in Gaussian signal.
    theta_lower, theta_upper : Support of the agent type.
    n_theta, n_s : Grid sizes for types and continuous signals.
    preferences : Optional override for utility and cost (default uses k).
    """

    k: float = 1.0
    theta_lower: float = 0.0
    theta_upper: float = 1.0
    tau: float = 0.5
    n_theta: int = 1000
    n_s: int = 1000
    preferences: Preferences | None = field(default=None, repr=False)

    def get_preferences(self) -> Preferences:
        """Return the active preference system (custom or default linear-quadratic)."""
        if self.preferences is not None:
            return self.preferences
        return LinearQuadraticPreferences(k=self.k)

"""Output container for a completed model run."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .settings import ModelSettings


@dataclass
class ModelResults:
    """Pointwise and aggregate outcomes from one model run."""

    theta: np.ndarray
    prior_density: np.ndarray
    shutdown_threshold: float
    w_baseline: np.ndarray
    w_signal: np.ndarray
    as_baseline: np.ndarray
    as_signal: np.ndarray
    pi_baseline: np.ndarray
    pi_signal: np.ndarray
    settings: ModelSettings = field(repr=False)

    @property
    def delta_w(self) -> np.ndarray:
        """Pointwise change E[W^sigma | theta] - W^phi."""
        return self.w_signal - self.w_baseline

    def _integrate(self, values: np.ndarray) -> float:
        dtheta = self.theta[1] - self.theta[0]
        return float(np.sum(values * self.prior_density * dtheta))

    @property
    def total_welfare_baseline(self) -> float:
        return self._integrate(self.w_baseline)

    @property
    def total_welfare_signal(self) -> float:
        return self._integrate(self.w_signal)

    @property
    def total_welfare_change(self) -> float:
        return self.total_welfare_signal - self.total_welfare_baseline

    def summary(self) -> dict[str, float]:
        """Ex ante summary statistics weighted by the prior f(theta)."""
        dtheta = self.theta[1] - self.theta[0]
        w = self.prior_density * dtheta
        dw = self.delta_w
        return {
            "shutdown_threshold": self.shutdown_threshold,
            "total_welfare_baseline": float(np.sum(self.w_baseline * w)),
            "total_welfare_signal": float(np.sum(self.w_signal * w)),
            "total_welfare_change": float(np.sum(dw * w)),
            "agent_surplus_change": float(np.sum((self.as_signal - self.as_baseline) * w)),
            "profit_change": float(np.sum((self.pi_signal - self.pi_baseline) * w)),
            "expansion_dividend_area": float(np.sum(np.maximum(dw, 0) * w)),
            "variance_penalty_area": float(np.sum(np.maximum(-dw, 0) * w)),
        }

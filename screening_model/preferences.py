"""
Agent utility and principal cost primitives.

The default specification matches the thesis:
    U(theta, q, T) = theta * q - T
    c(q) = (k/2) * q^2

Pass a custom Preferences object to run_model() to replace these primitives.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


class Preferences(Protocol):
    """Interface for utility, cost, and virtual accounting objects."""

    def gross_utility(self, theta: np.ndarray, q: np.ndarray) -> np.ndarray:
        """Gross utility u(theta, q) in U(theta, q, T) = u(theta, q) - T."""

    def cost(self, q: np.ndarray) -> np.ndarray:
        """Production cost c(q)."""

    def virtual_value(self, theta: np.ndarray, inverse_hazard: np.ndarray) -> np.ndarray:
        """Virtual type v used in the pointwise allocation problem."""

    def optimal_quantity(self, virtual_value: np.ndarray) -> np.ndarray:
        """Allocation q*(v), with shutdown where virtual_value <= 0."""

    def virtual_welfare(self, theta: np.ndarray, q: np.ndarray) -> np.ndarray:
        """Total virtual surplus W(theta, q) = u(theta, q) - c(q) on the grid."""

    def virtual_agent_surplus(self, inverse_hazard: np.ndarray, q: np.ndarray) -> np.ndarray:
        """Virtual agent surplus AS = H * q under the default accounting."""

    def virtual_profit(self, q: np.ndarray) -> np.ndarray:
        """Virtual principal profit Pi, consistent with W = AS + Pi."""


@dataclass(frozen=True)
class LinearQuadraticPreferences:
    """
    Default preferences from the thesis.

    U(theta, q, T) = theta * q - T
    c(q) = (k/2) * q^2

    Under regularity, the virtual value is v = theta - H and q*(v) = max{0, v/k}.
    """

    k: float = 1.0

    def gross_utility(self, theta: np.ndarray, q: np.ndarray) -> np.ndarray:
        return theta * q

    def cost(self, q: np.ndarray) -> np.ndarray:
        return 0.5 * self.k * q**2

    def virtual_value(self, theta: np.ndarray, inverse_hazard: np.ndarray) -> np.ndarray:
        return theta - inverse_hazard

    def optimal_quantity(self, virtual_value: np.ndarray) -> np.ndarray:
        return np.maximum(0.0, virtual_value / self.k)

    def virtual_welfare(self, theta: np.ndarray, q: np.ndarray) -> np.ndarray:
        return self.gross_utility(theta, q) - self.cost(q)

    def virtual_agent_surplus(self, inverse_hazard: np.ndarray, q: np.ndarray) -> np.ndarray:
        return inverse_hazard * q

    def virtual_profit(self, q: np.ndarray) -> np.ndarray:
        return self.cost(q)

"""
Screening model with imperfect signals (2.5-degree price discrimination).

Use this module to evaluate welfare and surplus for *your* setting:
  - prior f(theta)
  - signal likelihood pi(sigma | theta)  [joint h(theta, sigma)]
  - quadratic cost c(q) = (k/2) q^2 and utility U(theta,q,T) = theta*q - T

Minimal example
---------------
    from screening_model import ModelSettings, run_model, uniform_prior, gaussian_signal

    settings = ModelSettings(k=1.0, tau=0.5)
    result = run_model(
        prior=uniform_prior,
        signal=gaussian_signal,
        signal_type="continuous",
        settings=settings,
    )
    print(result.summary())

Custom prior / signal
---------------------
    def my_prior(theta, lower, upper):
        return ...  # density on [lower, upper], same shape as theta

    def my_signal(s, theta, tau=0.5):
        return ...  # pi(s | theta), same shape as broadcast (s, theta)

    result = run_model(prior=my_prior, signal=my_signal, settings=settings)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Literal, Optional, Sequence, Union

import numpy as np
from scipy.stats import beta as beta_dist
from scipy.stats import norm

SignalType = Literal["continuous", "discrete"]
PriorFunc = Callable[..., np.ndarray]
SignalFunc = Callable[..., np.ndarray]


# ---------------------------------------------------------------------------
# Settings & outputs
# ---------------------------------------------------------------------------

@dataclass
class ModelSettings:
    """
    Economic primitives and numerical grid.

    Parameters
    ----------
    k : Cost parameter in c(q) = (k/2) q^2.
    theta_lower, theta_upper : Support of the agent type theta.
    tau : Noise scale for the built-in Gaussian signal (if used).
    n_theta, n_s : Grid sizes for types and (continuous) signals.
    """

    k: float = 1.0
    theta_lower: float = 0.0
    theta_upper: float = 1.0
    tau: float = 0.5
    n_theta: int = 400
    n_s: int = 600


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


# ---------------------------------------------------------------------------
# Built-in priors and signals (optional shortcuts)
# ---------------------------------------------------------------------------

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
    """Beta(a,b) prior scaled to [lower, upper]."""
    x = (theta - lower) / (upper - lower)
    return beta_dist.pdf(x, a, b) / (upper - lower)


def gaussian_signal(s: np.ndarray, theta: np.ndarray, tau: float = 0.5, **_) -> np.ndarray:
    """pi(s|theta): s = theta + N(0, tau^2)."""
    return norm.pdf(s, loc=theta, scale=tau)


def binary_signal(s: np.ndarray, theta: np.ndarray, **_) -> np.ndarray:
    """pi(s|theta): P(s=1|theta)=theta, P(s=0|theta)=1-theta (types in [0,1])."""
    return np.where(s == 1, theta, 1.0 - theta)


# ---------------------------------------------------------------------------
# Core solver
# ---------------------------------------------------------------------------

def _build_likelihood_matrix(
    theta: np.ndarray,
    signal: SignalFunc,
    signal_type: SignalType,
    settings: ModelSettings,
    s_nodes: Optional[Sequence[float]],
    signal_kwargs: dict,
) -> np.ndarray:
    tau = signal_kwargs.get("tau", settings.tau)
    if signal_type == "continuous":
        lo, hi = settings.theta_lower, settings.theta_upper
        s_min, s_max = lo - 5.0 * tau, hi + 5.0 * tau
        s = np.linspace(s_min, s_max, settings.n_s)
        ds = s[1] - s[0]
        s_grid, theta_grid = np.meshgrid(s, theta, indexing="ij")
        return signal(s_grid, theta_grid, tau=tau, **signal_kwargs) * ds

    if s_nodes is None:
        raise ValueError("Discrete signals require s_nodes, e.g. s_nodes=[0, 1].")
    s = np.asarray(s_nodes, dtype=float)
    s_grid, theta_grid = np.meshgrid(s, theta, indexing="ij")
    return signal(s_grid, theta_grid, **signal_kwargs)


def run_model(
    prior: PriorFunc,
    signal: SignalFunc,
    *,
    signal_type: SignalType = "continuous",
    s_nodes: Optional[Sequence[float]] = None,
    settings: Optional[ModelSettings] = None,
    prior_kwargs: Optional[dict] = None,
    signal_kwargs: Optional[dict] = None,
) -> ModelResults:
    """
    Run the screening model for a given prior and signal.

    Parameters
    ----------
    prior : Callable(theta, lower, upper, **prior_kwargs) -> f(theta)
    signal : Callable(s, theta, **signal_kwargs) -> pi(s|theta)
    signal_type : "continuous" or "discrete"
    s_nodes : Signal values for discrete signals (e.g. [0, 1])
    settings : ModelSettings (k, type support, grid sizes)
    prior_kwargs, signal_kwargs : Extra arguments passed to your functions

    Returns
    -------
    ModelResults with baseline vs signal-expected welfare, AS, and profit.
    """
    cfg = settings or ModelSettings()
    pkw = prior_kwargs or {}
    skw = signal_kwargs or {}
    k = cfg.k

    theta = np.linspace(cfg.theta_lower + 1e-4, cfg.theta_upper - 1e-4, cfg.n_theta)
    dtheta = theta[1] - theta[0]

    f_theta = prior(theta, cfg.theta_lower, cfg.theta_upper, **pkw)
    f_theta = np.maximum(f_theta, 1e-12)

    likelihood = _build_likelihood_matrix(
        theta, signal, signal_type, cfg, s_nodes, skw
    )

    # Baseline (no signal): prior inverse hazard rate
    F_theta = np.cumsum(f_theta) * dtheta
    F_theta /= F_theta[-1]
    H_phi = (1.0 - F_theta) / f_theta
    H_phi[-1] = 0.0

    v_phi = theta - H_phi
    q_phi = np.maximum(0.0, v_phi) / k
    w_phi = theta * q_phi - 0.5 * k * q_phi**2
    as_phi = H_phi * q_phi
    pi_phi = 0.5 * k * q_phi**2

    active = np.where(q_phi > 0)[0]
    theta_0 = float(theta[active[0]]) if len(active) else cfg.theta_upper

    # Signal regime: h(theta, sigma) = pi(s|theta) f(theta)
    joint = likelihood * f_theta
    marginal_s = np.maximum(np.sum(joint, axis=1, keepdims=True) * dtheta, 1e-15)
    posterior = joint / marginal_s

    cdf_post = np.cumsum(posterior, axis=1) * dtheta
    cdf_post /= np.maximum(cdf_post[:, -1:], 1e-15)

    post_safe = np.maximum(posterior, 1e-15)
    H_sigma = (1.0 - cdf_post) / post_safe
    H_sigma[:, -1] = 0.0

    _, theta_grid = np.meshgrid(np.arange(likelihood.shape[0]), theta, indexing="ij")
    v_sigma = theta_grid - H_sigma
    q_sigma = np.maximum(0.0, v_sigma) / k
    w_sigma = theta_grid * q_sigma - 0.5 * k * q_sigma**2
    as_sigma = H_sigma * q_sigma
    pi_sigma = 0.5 * k * q_sigma**2

    cond_w = likelihood / np.maximum(np.sum(likelihood, axis=0), 1e-15)
    e_w = np.sum(w_sigma * cond_w, axis=0)
    e_as = np.sum(as_sigma * cond_w, axis=0)
    e_pi = np.sum(pi_sigma * cond_w, axis=0)

    return ModelResults(
        theta=theta,
        prior_density=f_theta,
        shutdown_threshold=theta_0,
        w_baseline=w_phi,
        w_signal=e_w,
        as_baseline=as_phi,
        as_signal=e_as,
        pi_baseline=pi_phi,
        pi_signal=e_pi,
        settings=cfg,
    )


# ---------------------------------------------------------------------------
# Convenience wrapper
# ---------------------------------------------------------------------------

def analyze(
    prior: Union[str, PriorFunc] = "uniform",
    signal: Union[str, SignalFunc] = "gaussian",
    *,
    signal_type: SignalType = "continuous",
    s_nodes: Optional[Sequence[float]] = None,
    settings: Optional[ModelSettings] = None,
    prior_kwargs: Optional[dict] = None,
    signal_kwargs: Optional[dict] = None,
) -> ModelResults:
    """
    High-level entry point with string shortcuts.

    prior  : "uniform", "beta", or a custom callable
    signal : "gaussian", "binary", or a custom callable
    """
    prior_map = {"uniform": uniform_prior, "beta": beta_prior}
    signal_map = {"gaussian": gaussian_signal, "binary": binary_signal}

    prior_fn = prior_map[prior] if isinstance(prior, str) else prior
    signal_fn = signal_map[signal] if isinstance(signal, str) else signal

    if isinstance(signal, str) and signal == "binary":
        signal_type = "discrete"
        s_nodes = s_nodes or [0, 1]

    return run_model(
        prior_fn,
        signal_fn,
        signal_type=signal_type,
        s_nodes=s_nodes,
        settings=settings,
        prior_kwargs=prior_kwargs,
        signal_kwargs=signal_kwargs,
    )


if __name__ == "__main__":
    print("=== Example 1: uniform prior + Gaussian signal ===")
    res1 = analyze(
        prior="uniform",
        signal="gaussian",
        settings=ModelSettings(k=1.0, tau=0.5),
    )
    for key, val in res1.summary().items():
        print(f"  {key}: {val:.6f}")

    print("\n=== Example 2: Beta(8,2) prior + binary signal ===")
    res2 = analyze(
        prior="beta",
        signal="binary",
        settings=ModelSettings(k=1.0),
        prior_kwargs={"a": 8, "b": 2},
    )
    for key, val in res2.summary().items():
        print(f"  {key}: {val:.6f}")

    print("\n=== Example 3: custom prior (triangular) ===")

    def triangular_prior(theta, lower, upper, **__):
        mid = 0.5 * (lower + upper)
        height = 2.0 / (upper - lower)
        return np.where(theta <= mid, height * (theta - lower) / (mid - lower), height * (upper - theta) / (upper - mid))

    res3 = run_model(
        prior=triangular_prior,
        signal=gaussian_signal,
        settings=ModelSettings(k=1.0, tau=0.4),
    )
    print(f"  total_welfare_change: {res3.summary()['total_welfare_change']:.6f}")

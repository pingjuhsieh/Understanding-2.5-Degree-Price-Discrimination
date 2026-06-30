"""
Core solver: imperfect-signal screening with exogenous information structures.
"""

from __future__ import annotations

from typing import Callable, Literal, Optional, Sequence, Union

import numpy as np

from .preferences import Preferences
from .priors import beta_prior, uniform_prior
from .results import ModelResults
from .settings import ModelSettings
from .signals import binary_signal, gaussian_signal

SignalType = Literal["continuous", "discrete"]
PriorFunc = Callable[..., np.ndarray]
SignalFunc = Callable[..., np.ndarray]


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


def _evaluate_regime(
    prefs: Preferences,
    theta: np.ndarray,
    inverse_hazard: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute q, W, AS, Pi for one inverse-hazard field (baseline or posterior)."""
    v = prefs.virtual_value(theta, inverse_hazard)
    q = prefs.optimal_quantity(v)
    w = prefs.virtual_welfare(theta, q)
    as_ = prefs.virtual_agent_surplus(inverse_hazard, q)
    pi = prefs.virtual_profit(q)
    return q, w, as_, pi


def run_model(
    prior: PriorFunc,
    signal: SignalFunc,
    *,
    signal_type: SignalType = "continuous",
    s_nodes: Optional[Sequence[float]] = None,
    settings: Optional[ModelSettings] = None,
    preferences: Optional[Preferences] = None,
    prior_kwargs: Optional[dict] = None,
    signal_kwargs: Optional[dict] = None,
) -> ModelResults:
    """
    Run the screening model for a given prior, signal, and preferences.

    Parameters
    ----------
    prior : Callable(theta, lower, upper, **kwargs) -> f(theta)
    signal : Callable(s, theta, **kwargs) -> pi(s|theta)
    signal_type : "continuous" or "discrete"
    s_nodes : Signal values for discrete signals (e.g. [0, 1])
    settings : Grid, tau, and default cost parameter k
    preferences : Optional utility/cost system (overrides settings.get_preferences())
    prior_kwargs, signal_kwargs : Extra arguments for prior and signal callables
    """
    cfg = settings or ModelSettings()
    prefs = preferences or cfg.get_preferences()
    pkw = prior_kwargs or {}
    skw = signal_kwargs or {}

    theta = np.linspace(cfg.theta_lower + 1e-4, cfg.theta_upper - 1e-4, cfg.n_theta)
    dtheta = theta[1] - theta[0]

    f_theta = prior(theta, cfg.theta_lower, cfg.theta_upper, **pkw)
    f_theta = np.maximum(f_theta, 1e-12)

    likelihood = _build_likelihood_matrix(
        theta, signal, signal_type, cfg, s_nodes, skw
    )

    # No-signal benchmark
    F_theta = np.cumsum(f_theta) * dtheta
    F_theta /= F_theta[-1]
    H_phi = (1.0 - F_theta) / f_theta
    H_phi[-1] = 0.0

    q_phi, w_phi, as_phi, pi_phi = _evaluate_regime(prefs, theta, H_phi)

    active = np.where(q_phi > 0)[0]
    theta_0 = float(theta[active[0]]) if len(active) else cfg.theta_upper

    # Signal-conditional posteriors
    joint = likelihood * f_theta
    marginal_s = np.maximum(np.sum(joint, axis=1, keepdims=True) * dtheta, 1e-15)
    posterior = joint / marginal_s

    cdf_post = np.cumsum(posterior, axis=1) * dtheta
    cdf_post /= np.maximum(cdf_post[:, -1:], 1e-15)

    post_safe = np.maximum(posterior, 1e-15)
    H_sigma = (1.0 - cdf_post) / post_safe
    H_sigma[:, -1] = 0.0

    _, theta_grid = np.meshgrid(np.arange(likelihood.shape[0]), theta, indexing="ij")
    v_sigma = prefs.virtual_value(theta_grid, H_sigma)
    q_sigma = prefs.optimal_quantity(v_sigma)
    w_sigma = prefs.virtual_welfare(theta_grid, q_sigma)
    as_sigma = prefs.virtual_agent_surplus(H_sigma, q_sigma)
    pi_sigma = prefs.virtual_profit(q_sigma)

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


def analyze(
    prior: Union[str, PriorFunc] = "uniform",
    signal: Union[str, SignalFunc] = "gaussian",
    *,
    signal_type: SignalType = "continuous",
    s_nodes: Optional[Sequence[float]] = None,
    settings: Optional[ModelSettings] = None,
    preferences: Optional[Preferences] = None,
    prior_kwargs: Optional[dict] = None,
    signal_kwargs: Optional[dict] = None,
) -> ModelResults:
    """
    Convenience entry point with string shortcuts for built-in priors and signals.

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
        preferences=preferences,
        prior_kwargs=prior_kwargs,
        signal_kwargs=signal_kwargs,
    )

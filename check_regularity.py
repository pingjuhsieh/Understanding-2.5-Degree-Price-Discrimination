"""
Check that posterior inverse hazard rates are strictly decreasing on the
grids used in the paper (Assumption Regularity). Writes regularity_check.txt.
Not a figure.

    python3 check_regularity.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from screening_model.priors import beta_prior, uniform_prior
from screening_model.settings import ModelSettings
from screening_model.signals import binary_signal, gaussian_signal
from screening_model.solver import run_model


def posterior_H(prior, signal, settings, signal_type="continuous", s_nodes=None, prior_kwargs=None):
    """Recompute H(θ|σ) the same way as the solver and test monotonicity."""
    cfg = settings
    theta = np.linspace(cfg.theta_lower + 1e-4, cfg.theta_upper - 1e-4, cfg.n_theta)
    dtheta = theta[1] - theta[0]
    f = prior(theta, cfg.theta_lower, cfg.theta_upper, **(prior_kwargs or {}))
    f = np.maximum(f, 1e-12)

    if signal_type == "continuous":
        tau = cfg.tau
        s = np.linspace(cfg.theta_lower - 5 * tau, cfg.theta_upper + 5 * tau, cfg.n_s)
        ds = s[1] - s[0]
        sg, tg = np.meshgrid(s, theta, indexing="ij")
        like = signal(sg, tg, tau=tau) * ds
    else:
        s = np.asarray(s_nodes, dtype=float)
        sg, tg = np.meshgrid(s, theta, indexing="ij")
        like = signal(sg, tg)

    joint = like * f
    marg = np.maximum(np.sum(joint, axis=1, keepdims=True) * dtheta, 1e-15)
    post = joint / marg
    cdf = np.cumsum(post, axis=1) * dtheta
    cdf /= np.maximum(cdf[:, -1:], 1e-15)
    # Discrete log-concavity of the posterior: Δ² log f ≤ 0 on cells
    # that carry mass. H itself is noisy where f is near zero (left tail
    # of Beta(8,2)), so we test the primitive, not the ratio (1-F)/f.
    logp = np.log(np.maximum(post, 1e-300))
    d2 = logp[:, 2:] - 2.0 * logp[:, 1:-1] + logp[:, :-2]
    mass = post[:, 1:-1]
    mask = mass > 1e-8
    if not np.any(mask):
        return 0.0, 1.0, 0.0
    vals = d2[mask]
    return float(np.max(vals)), float(np.mean(vals <= 1e-8)), float(np.mean(mask))


def main():
    specs = [
        ("uniform[0,1] gaussian", uniform_prior, gaussian_signal, "continuous", None, None,
         ModelSettings(n_theta=400, n_s=400, tau=0.5)),
        ("uniform[0,1] gaussian τ=0.08", uniform_prior, gaussian_signal, "continuous", None, None,
         ModelSettings(n_theta=400, n_s=400, tau=0.08)),
        ("uniform[0.6,1] gaussian", uniform_prior, gaussian_signal, "continuous", None, None,
         ModelSettings(n_theta=400, n_s=400, tau=0.5, theta_lower=0.6)),
        ("uniform[0,1] binary", uniform_prior, binary_signal, "discrete", [0, 1], None,
         ModelSettings(n_theta=400, n_s=2)),
        ("Beta(8,2) gaussian", beta_prior, gaussian_signal, "continuous", None, {"a": 8, "b": 2},
         ModelSettings(n_theta=400, n_s=400, tau=0.5)),
        ("Beta(8,2) binary", beta_prior, binary_signal, "discrete", [0, 1], {"a": 8, "b": 2},
         ModelSettings(n_theta=400, n_s=2)),
        ("Beta(2,8) gaussian", beta_prior, gaussian_signal, "continuous", None, {"a": 2, "b": 8},
         ModelSettings(n_theta=400, n_s=400, tau=0.5)),
        ("Beta(2,8) binary", beta_prior, binary_signal, "discrete", [0, 1], {"a": 2, "b": 8},
         ModelSettings(n_theta=400, n_s=2)),
    ]
    print(f"{'spec':<34} max Δ²log f  share concave  mass")
    out = []
    for name, prior, signal, st, nodes, pkw, cfg in specs:
        mx, share, mass = posterior_H(prior, signal, cfg, st, nodes, pkw)
        print(f"{name:<34} {mx:+.4e}     {share:.4f}      {mass:.3f}")
        out.append((name, mx, share, mass))

    sidecar = os.path.join(os.path.dirname(os.path.abspath(__file__)), "regularity_check.txt")
    with open(sidecar, "w") as f:
        for name, mx, share, mass in out:
            f.write(f"{name}\tmax_d2log={mx:.6e}\tshare_concave={share:.4f}\tmass={mass:.3f}\n")
    print(f"wrote {sidecar}")


if __name__ == "__main__":
    main()

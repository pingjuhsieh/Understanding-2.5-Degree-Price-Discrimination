"""
Plotting utilities for thesis Figure 2.

Uses the core solver in screening_model.py. For numbers only (no matplotlib),
import screening_model directly.
"""

from __future__ import annotations

from typing import Literal, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np

from screening_model import (
    ModelResults,
    ModelSettings,
    beta_prior,
    binary_signal,
    gaussian_signal,
    run_model,
    uniform_prior,
)

SignalType = Literal["continuous", "discrete"]


# ---------------------------------------------------------------------------
# Plot styling
# ---------------------------------------------------------------------------

from dataclasses import dataclass


@dataclass
class PlotStyle:
    """Visual tuning for Figure 2. Increase fill_alpha_* for stronger shading."""

    fill_alpha_green: float = 0.42
    fill_alpha_red: float = 0.38
    fill_color_green: str = "green"
    fill_color_red: str = "red"
    welfare_linewidth: float = 2.4
    as_pi_linewidth: float = 0.9
    as_pi_alpha: float = 0.55
    label_fontsize: int = 12
    axis_fontsize: int = 11
    title_fontsize: int = 12
    y_margin_top: float = 1.22


DEFAULT_PLOT_STYLE = PlotStyle()


# Backward-compatible aliases
continuous_normal_noise = gaussian_signal
discrete_binary_signal = binary_signal


@dataclass
class SimulationResult:
    """Adapter so plotting code can use screening_model output."""

    theta: np.ndarray
    theta_0: float
    W_phi: np.ndarray
    E_W_sigma: np.ndarray
    AS_phi: np.ndarray
    E_AS_sigma: np.ndarray
    Pi_phi: np.ndarray
    E_Pi_sigma: np.ndarray
    config: ModelSettings

    @classmethod
    def from_model_results(cls, res: ModelResults) -> SimulationResult:
        return cls(
            theta=res.theta,
            theta_0=res.shutdown_threshold,
            W_phi=res.w_baseline,
            E_W_sigma=res.w_signal,
            AS_phi=res.as_baseline,
            E_AS_sigma=res.as_signal,
            Pi_phi=res.pi_baseline,
            E_Pi_sigma=res.pi_signal,
            config=res.settings,
        )


def run_simulation(
    prior_func,
    likelihood_func,
    signal_type: SignalType = "continuous",
    s_nodes: Optional[Sequence[float]] = None,
    config: Optional[ModelSettings] = None,
    **prior_kwargs,
) -> SimulationResult:
    """Run model and return plotting-friendly result object."""
    res = run_model(
        prior_func,
        likelihood_func,
        signal_type=signal_type,
        s_nodes=s_nodes,
        settings=config,
        prior_kwargs=prior_kwargs,
    )
    return SimulationResult.from_model_results(res)


# Legacy name
ModelConfig = ModelSettings


def _region_label_xy(theta, y_lo, y_hi, region, th_l, th_u, max_y):
    gap = np.abs(y_hi - y_lo)
    if region == "dividend":
        mask = (y_hi > y_lo + 1e-12) & (theta <= th_l + 0.45 * (th_u - th_l))
        fallback_x, fallback_y = th_l + 0.18, max_y * 0.22
    else:
        mask = (y_hi > y_lo + 1e-12) & (theta >= th_l + 0.55 * (th_u - th_l))
        fallback_x, fallback_y = th_u - 0.10, max_y * 0.78

    if not mask.any():
        return fallback_x, fallback_y

    weights = gap[mask]
    if weights.sum() <= 0:
        return fallback_x, fallback_y

    t = theta[mask]
    mid = 0.5 * (y_lo[mask] + y_hi[mask])
    x = float(np.average(t, weights=weights))
    y = float(np.average(mid, weights=weights))

    if region == "penalty":
        band_top = float(np.max(np.maximum(y_lo[mask], y_hi[mask])))
        y = max(y, band_top + 0.06 * max_y)
        y = min(y, max_y * 0.92)
        x = min(max(x, th_l + 0.55 * (th_u - th_l)), th_u - 0.04)
    else:
        y = max(y, max_y * 0.08)
        y = min(y, max_y * 0.38)
        x = max(x, th_l + 0.06)

    return x, y


def _style_panel(ax, res, panel_title, show_ylabel, th_l, th_u, style=DEFAULT_PLOT_STYLE):
    theta = res.theta
    W_phi, E_W = res.W_phi, res.E_W_sigma
    AS_phi, E_AS = res.AS_phi, res.E_AS_sigma
    Pi_phi, E_Pi = res.Pi_phi, res.E_Pi_sigma
    theta_0 = res.theta_0
    max_y = max(np.max(W_phi), np.max(E_W), np.max(Pi_phi), np.max(E_Pi))

    ax.fill_between(
        theta, W_phi, E_W, where=(E_W > W_phi), interpolate=True,
        color=style.fill_color_green, alpha=style.fill_alpha_green, zorder=1,
    )
    ax.fill_between(
        theta, W_phi, E_W, where=(E_W <= W_phi), interpolate=True,
        color=style.fill_color_red, alpha=style.fill_alpha_red, zorder=1,
    )

    line_as, = ax.plot(theta, AS_phi, color="steelblue", linewidth=style.as_pi_linewidth,
                       alpha=style.as_pi_alpha, zorder=2)
    ax.plot(theta, E_AS, color="steelblue", linewidth=style.as_pi_linewidth,
            alpha=style.as_pi_alpha, linestyle="--", zorder=2)
    line_pi, = ax.plot(theta, Pi_phi, color="firebrick", linewidth=style.as_pi_linewidth,
                       alpha=style.as_pi_alpha, zorder=2)
    ax.plot(theta, E_Pi, color="firebrick", linewidth=style.as_pi_linewidth,
            alpha=style.as_pi_alpha, linestyle="--", zorder=2)

    line_w_base, = ax.plot(theta, W_phi, color="black", linewidth=style.welfare_linewidth, zorder=4)
    line_w_exp, = ax.plot(theta, E_W, color="black", linewidth=style.welfare_linewidth,
                          linestyle="--", zorder=4)

    ax.set_xlim(th_l, th_u + 0.04)
    ax.set_ylim(-0.02, max_y * style.y_margin_top)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_yticks([])
    ax.set_xticks([th_l, theta_0, th_u])
    ax.set_xticklabels(
        [rf"$\underline{{\theta}}$", rf"$\theta_0\approx{theta_0:.2f}$", rf"$\bar{{\theta}}$"],
        fontsize=style.axis_fontsize,
    )
    ax.set_xlabel(r"Type $\theta$", fontsize=style.axis_fontsize)
    if show_ylabel:
        ax.set_ylabel(r"Virtual payoffs", fontsize=style.axis_fontsize)
    ax.set_title(panel_title, fontsize=style.title_fontsize, loc="left")

    for v in [th_l, theta_0, th_u]:
        ax.axvline(v, color="gray", linestyle=":", linewidth=1.0, zorder=0)

    div_x, div_y = _region_label_xy(theta, W_phi, E_W, "dividend", th_l, th_u, max_y)
    pen_x, pen_y = _region_label_xy(theta, E_W, W_phi, "penalty", th_l, th_u, max_y)
    ax.text(div_x, div_y, r"\textbf{Dividend}", color="darkgreen", fontsize=style.label_fontsize,
            ha="center", va="center", zorder=5)
    ax.text(pen_x, pen_y, r"\textbf{Penalty}", color="darkred", fontsize=style.label_fontsize,
            ha="center", va="bottom", zorder=5)

    return line_w_base, line_w_exp, line_as, line_pi


def plot_figure2_panels(
    panel_specs: Sequence[dict],
    *,
    figsize: tuple = (13, 14),
    save_path: Optional[str] = "output1.png",
    use_tex: bool = True,
    style: PlotStyle = DEFAULT_PLOT_STYLE,
) -> plt.Figure:
    if use_tex:
        plt.rcParams.update({
            "text.usetex": True,
            "font.family": "serif",
            "font.serif": ["Computer Modern Roman"],
            "font.size": 11,
            "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}",
        })
    else:
        plt.rcParams.update({"text.usetex": False, "font.size": 11})

    n_rows = len(panel_specs) // 2
    fig, axs = plt.subplots(n_rows, 2, figsize=figsize)
    axs = np.atleast_2d(axs)

    th_l = panel_specs[0].get("config", ModelSettings()).theta_lower
    th_u = panel_specs[0].get("config", ModelSettings()).theta_upper

    legend_handles = None
    for i, spec in enumerate(panel_specs):
        row, col = divmod(i, 2)
        res = run_simulation(
            spec["prior_func"],
            spec["likelihood_func"],
            signal_type=spec["signal_type"],
            s_nodes=spec.get("s_nodes"),
            config=spec.get("config", ModelSettings()),
            **spec.get("prior_kwargs", {}),
        )
        legend_handles = _style_panel(
            axs[row, col], res, spec["title"], col == 0, th_l, th_u, style
        )

    fig.legend(
        legend_handles,
        [
            r"Baseline welfare $W^\phi$",
            r"Expected welfare $\mathbb{E}[W^\sigma]$",
            r"Baseline $\widetilde{AS}^\phi$",
            r"Baseline $\widetilde{\Pi}^\phi$",
        ],
        loc="lower center", ncol=4, fontsize=11, frameon=False, bbox_to_anchor=(0.5, -0.01),
    )
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.06, hspace=0.38, wspace=0.22)
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


def default_figure2_specs(tau: float = 0.5, k: float = 1.0) -> list[dict]:
    base = ModelSettings(k=k, tau=tau)

    def spec(prior_func, prior_label, prior_kwargs, signal_type, signal_label, s_nodes=None):
        return {
            "prior_func": prior_func,
            "prior_kwargs": prior_kwargs,
            "likelihood_func": gaussian_signal if signal_type == "continuous" else binary_signal,
            "signal_type": signal_type,
            "s_nodes": s_nodes,
            "config": ModelSettings(
                k=base.k, tau=base.tau,
                theta_lower=base.theta_lower, theta_upper=base.theta_upper,
            ),
            "title": rf"{prior_label} + {signal_label}",
        }

    rows = [
        ("Uniform", uniform_prior, {}),
        (r"Beta$(8,2)$", beta_prior, {"a": 8, "b": 2}),
        (r"Beta$(2,8)$", beta_prior, {"a": 2, "b": 8}),
    ]
    cols = [
        ("continuous normal ($\\tau=0.5$)", "continuous", None),
        ("discrete binary", "discrete", [0, 1]),
    ]

    panels, idx = [], 0
    for prior_label, prior_func, pkw in rows:
        for signal_label, signal_type, s_nodes in cols:
            letter = "abcdef"[idx]
            panels.append({
                **spec(prior_func, prior_label, pkw, signal_type, signal_label, s_nodes),
                "title": rf"({letter}) {prior_label} prior, {signal_label}",
            })
            idx += 1
    return panels


if __name__ == "__main__":
    import os

    tex_bin = "/Library/TeX/texbin"
    if tex_bin not in os.environ.get("PATH", ""):
        os.environ["PATH"] = tex_bin + os.pathsep + os.environ.get("PATH", "")

    style = PlotStyle(fill_alpha_green=0.48, fill_alpha_red=0.44, label_fontsize=12,
                      as_pi_linewidth=0.85, as_pi_alpha=0.5)
    plot_figure2_panels(default_figure2_specs(), save_path="output1.png", use_tex=True, style=style)
    print("Saved output1.png")

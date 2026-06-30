"""
Draw a single welfare-decomposition panel.

This module handles visualization only. Pass in a ModelResults object from
screening_model; it does not run the solver or assemble multi-panel layouts.

    from screening_model import analyze, ModelSettings
    from plot_welfare_figure import PlotStyle, configure_plotting, draw_welfare_panel

    result = analyze(prior="uniform", signal="gaussian", settings=ModelSettings())
    fig, ax = plt.subplots()
    configure_plotting(use_tex=False)
    draw_welfare_panel(ax, result, title="Uniform + Gaussian")
"""

from __future__ import annotations

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np

from screening_model import ModelResults


@dataclass
class PlotStyle:
    """Colors and line weights for one welfare panel."""

    fill_alpha_green: float = 0.48
    fill_alpha_red: float = 0.44
    fill_color_green: str = "green"
    fill_color_red: str = "red"
    welfare_linewidth: float = 2.4
    as_pi_linewidth: float = 0.9
    as_pi_alpha: float = 0.55
    label_fontsize: int = 12
    axis_fontsize: int = 11
    title_fontsize: int = 12
    y_margin_top: float = 1.22


DEFAULT_STYLE = PlotStyle()


def configure_plotting(*, use_tex: bool = True) -> None:
    """Set matplotlib defaults for thesis-style labels."""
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


def _label_xy(theta, y_lo, y_hi, region, th_l, th_u, max_y):
    """Place Dividend / Penalty text near the largest shaded band."""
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


def draw_welfare_panel(
    ax,
    result: ModelResults,
    title: str,
    *,
    show_ylabel: bool = True,
    th_l: float | None = None,
    th_u: float | None = None,
    style: PlotStyle = DEFAULT_STYLE,
    use_tex: bool = True,
):
    """
    Draw one welfare-decomposition panel on the given axes.

    Layers (bottom to top):
      1. Green / red fill — expansion dividend / variance penalty
      2. Thin blue & red lines — virtual agent surplus & profit (solid=baseline, dashed=expected)
      3. Bold black lines — total welfare W^phi (solid) and E[W^sigma|theta] (dashed)
    """
    theta = result.theta
    w_base = result.w_baseline
    w_exp = result.w_signal
    as_base = result.as_baseline
    as_exp = result.as_signal
    pi_base = result.pi_baseline
    pi_exp = result.pi_signal
    theta_0 = result.shutdown_threshold

    th_l = result.settings.theta_lower if th_l is None else th_l
    th_u = result.settings.theta_upper if th_u is None else th_u
    max_y = max(np.max(w_base), np.max(w_exp), np.max(pi_base), np.max(pi_exp))

    ax.fill_between(
        theta, w_base, w_exp, where=(w_exp > w_base), interpolate=True,
        color=style.fill_color_green, alpha=style.fill_alpha_green, zorder=1,
    )
    ax.fill_between(
        theta, w_base, w_exp, where=(w_exp <= w_base), interpolate=True,
        color=style.fill_color_red, alpha=style.fill_alpha_red, zorder=1,
    )

    line_as, = ax.plot(
        theta, as_base, color="steelblue",
        linewidth=style.as_pi_linewidth, alpha=style.as_pi_alpha, zorder=2,
    )
    ax.plot(
        theta, as_exp, color="steelblue",
        linewidth=style.as_pi_linewidth, alpha=style.as_pi_alpha,
        linestyle="--", zorder=2,
    )
    line_pi, = ax.plot(
        theta, pi_base, color="firebrick",
        linewidth=style.as_pi_linewidth, alpha=style.as_pi_alpha, zorder=2,
    )
    ax.plot(
        theta, pi_exp, color="firebrick",
        linewidth=style.as_pi_linewidth, alpha=style.as_pi_alpha,
        linestyle="--", zorder=2,
    )

    line_w_base, = ax.plot(
        theta, w_base, color="black", linewidth=style.welfare_linewidth, zorder=4,
    )
    line_w_exp, = ax.plot(
        theta, w_exp, color="black", linewidth=style.welfare_linewidth,
        linestyle="--", zorder=4,
    )

    ax.set_xlim(th_l, th_u + 0.04)
    ax.set_ylim(-0.02, max_y * style.y_margin_top)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_yticks([])
    ax.set_xticks([th_l, theta_0, th_u])

    if use_tex:
        xticklabels = [
            rf"$\underline{{\theta}}$",
            rf"$\theta_0\approx{theta_0:.2f}$",
            rf"$\bar{{\theta}}$",
        ]
        div_label, pen_label = r"\textbf{Dividend}", r"\textbf{Penalty}"
    else:
        xticklabels = [
            r"$\theta_{\min}$",
            rf"$\theta_0 \approx {theta_0:.2f}$",
            r"$\theta_{\max}$",
        ]
        div_label, pen_label = "Dividend", "Penalty"

    ax.set_xticklabels(xticklabels, fontsize=style.axis_fontsize)
    ax.set_xlabel(r"Type $\theta$", fontsize=style.axis_fontsize)
    if show_ylabel:
        ax.set_ylabel(r"Virtual payoffs", fontsize=style.axis_fontsize)
    ax.set_title(title, fontsize=style.title_fontsize, loc="left")

    for v in [th_l, theta_0, th_u]:
        ax.axvline(v, color="gray", linestyle=":", linewidth=1.0, zorder=0)

    div_x, div_y = _label_xy(theta, w_base, w_exp, "dividend", th_l, th_u, max_y)
    pen_x, pen_y = _label_xy(theta, w_exp, w_base, "penalty", th_l, th_u, max_y)
    ax.text(
        div_x, div_y, div_label, color="darkgreen",
        fontsize=style.label_fontsize, ha="center", va="center", zorder=5,
    )
    ax.text(
        pen_x, pen_y, pen_label, color="darkred",
        fontsize=style.label_fontsize, ha="center", va="bottom", zorder=5,
    )

    return line_w_base, line_w_exp, line_as, line_pi

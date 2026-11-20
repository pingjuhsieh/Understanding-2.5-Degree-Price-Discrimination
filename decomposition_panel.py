"""
Draw a single welfare-decomposition panel.

This module handles visualization only. Pass in a ModelResults object from
screening_model; it does not run the solver or assemble multi-panel layouts.

    from screening_model import analyze, ModelSettings
    from decomposition_panel import PlotStyle, configure_plotting, draw_welfare_panel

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
    label_x_shift: float = 0.2   # dividend: shift left by this × type span
    label_x_shift_penalty: float = 0.01   # penalty: smaller shift to the right
    label_x_margin: float = 0.02   # keep dividend text at or right of th_l + margin × span
    label_y_shift: float = 0.04   # vertical offset above the band top
    penalty_y_extra: float = 0.7   # extra lift so Penalty sits clearly above W^phi
    arrow_lw: float = 1.1
    # area_scale_exp=None picks ×10^n per value (mantissa in [1, 10)); set int to fix exponent.
    area_scale_exp: int | None = None
    area_display_decimals: int = 2


DEFAULT_STYLE = PlotStyle()


def _format_area_mantissa(value: float, *, decimals: int) -> str:
    """Format a numeric string, dropping trailing zeros."""
    text = f"{value:.{decimals}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


def _adaptive_sci_notation(value: float, *, decimals: int) -> str:
    """Write value as mantissa × 10^n with mantissa in [1, 10)."""
    if abs(value) < 1e-15:
        return "0"

    av = abs(value)
    if av >= 0.01:
        return _format_area_mantissa(value, decimals=decimals)

    exp = int(np.floor(np.log10(av)))
    mantissa = value / (10.0 ** exp)
    while abs(mantissa) >= 10.0 - 1e-12:
        mantissa /= 10.0
        exp += 1
    while 0 < abs(mantissa) < 1.0:
        mantissa *= 10.0
        exp -= 1

    num = _format_area_mantissa(mantissa, decimals=decimals)
    if exp == 0:
        return num
    return rf"{num} \times 10^{{{exp}}}"


def _area_value_text(value: float, *, style: PlotStyle, use_tex: bool) -> str:
    """Format a prior-weighted welfare area for panel annotations."""
    del use_tex  # same math string for tex and mathtext callers
    if abs(value) < 1e-15:
        return "0"

    if style.area_scale_exp is not None:
        scaled = value * (10 ** (-style.area_scale_exp))
        decimals = style.area_display_decimals + (1 if scaled < 1 else 0)
        num = _format_area_mantissa(scaled, decimals=decimals)
        exp = style.area_scale_exp
        if exp == 0:
            return num
        return rf"{num} \times 10^{{{exp}}}"

    return _adaptive_sci_notation(value, decimals=style.area_display_decimals)


def _area_annotation_label(name: str, value: str, *, use_tex: bool) -> str:
    """Two-line, left-aligned label: name on first line, value on second."""
    if use_tex:
        return rf"\shortstack[l]{{\textbf{{{name}}}\\ $= {value}$}}"
    return rf"$\begin{{array}}{{l}}\mathrm{{{name}}}\\ = {value}\end{{array}}$"


def _welfare_area_labels(
    result: ModelResults,
    *,
    use_tex: bool,
    style: PlotStyle,
) -> tuple[str, str]:
    """Build Dividend / Penalty labels with prior-weighted shaded areas."""
    areas = result.summary()
    div = _area_value_text(areas["expansion_dividend_area"], style=style, use_tex=use_tex)
    pen = _area_value_text(areas["variance_penalty_area"], style=style, use_tex=use_tex)
    return (
        _area_annotation_label("Dividend", div, use_tex=use_tex),
        _area_annotation_label("Penalty", pen, use_tex=use_tex),
    )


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


def _annotate_max_gap(
    ax,
    theta: np.ndarray,
    y_lo: np.ndarray,
    y_hi: np.ndarray,
    *,
    label: str,
    color: str,
    side: str,
    th_l: float,
    th_u: float,
    max_y: float,
    style: PlotStyle,
    use_tex: bool = True,
) -> None:
    """
    Place a label with an arrow at the type theta where |y_hi - y_lo| is largest.

    The arrow tip sits on the top of the shaded band at that theta.
    Dividend text is offset above-left; Penalty above-right (smaller horizontal shift).
    """
    gap = y_hi - y_lo
    mask = gap > 1e-12
    if not mask.any():
        return

    idx = int(np.argmax(np.where(mask, gap, -np.inf)))
    anchor_x = float(theta[idx])
    anchor_y = float(y_hi[idx])  # top of the filled band (= W^phi for penalty regions)

    span = th_u - th_l
    y_shift = style.label_y_shift * max_y
    x_margin = style.label_x_margin * span

    if side == "left":
        text_x = max(th_l + x_margin, anchor_x - style.label_x_shift * span)
        ha = "left"
        text_y = anchor_y + y_shift
    else:
        text_x = anchor_x + style.label_x_shift_penalty * span
        ha = "left"
        # Keep Penalty clearly above the baseline welfare curve at this type
        text_y = anchor_y + y_shift + style.penalty_y_extra * max_y
        text_y = max(text_y, anchor_y + 0.035 * max_y)

    text_y = min(text_y, max_y * style.y_margin_top * 0.96)

    ax.annotate(
        label,
        xy=(anchor_x, anchor_y),
        xytext=(text_x, text_y),
        arrowprops=dict(
            arrowstyle="->",
            color=color,
            lw=style.arrow_lw,
            shrinkA=0,
            shrinkB=2,
        ),
        color=color,
        fontsize=style.label_fontsize,
        ha=ha,
        va="bottom",
        zorder=5,
        usetex=use_tex,
    )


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
            rf"$\underline{{v}}$",
            rf"$v_0\approx{theta_0:.2f}$",
            rf"$\bar{{v}}$",
        ]
    else:
        xticklabels = [
            r"$v_{\min}$",
            rf"$v_0 \approx {theta_0:.2f}$",
            r"$v_{\max}$",
        ]

    div_label, pen_label = _welfare_area_labels(
        result, use_tex=use_tex, style=style,
    )

    ax.set_xticklabels(xticklabels, fontsize=style.axis_fontsize)
    ax.set_xlabel(r"Value $v$", fontsize=style.axis_fontsize)
    if show_ylabel:
        ax.set_ylabel(r"Virtual payoffs", fontsize=style.axis_fontsize)
    ax.set_title(title, fontsize=style.title_fontsize, loc="left")

    for v in [th_l, theta_0, th_u]:
        ax.axvline(v, color="gray", linestyle=":", linewidth=1.0, zorder=0)

    _annotate_max_gap(
        ax, theta, w_base, w_exp,
        label=div_label, color="darkgreen", side="left",
        th_l=th_l, th_u=th_u, max_y=max_y, style=style, use_tex=use_tex,
    )
    _annotate_max_gap(
        ax, theta, w_exp, w_base,
        label=pen_label, color="darkred", side="right",
        th_l=th_l, th_u=th_u, max_y=max_y, style=style, use_tex=use_tex,
    )

    return line_w_base, line_w_exp, line_as, line_pi

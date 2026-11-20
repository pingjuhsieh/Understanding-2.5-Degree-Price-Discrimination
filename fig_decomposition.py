#!/usr/bin/env python3
"""
Paper figure fig:welfare_4panel, saved as output1.png.

Six welfare-decomposition panels (uniform, Beta(8,2), Beta(2,8); normal and
binary). Each panel is drawn by decomposition_panel.draw_welfare_panel.

    python3 fig_decomposition.py
    python3 fig_decomposition.py --tau 0.9 --k 0.7 --no-tex
"""

from __future__ import annotations

import argparse
from typing import Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np

from decomposition_panel import (
    DEFAULT_STYLE,
    PlotStyle,
    configure_plotting,
    draw_welfare_panel,
)
from screening_model import (
    ModelSettings,
    beta_prior,
    binary_signal,
    gaussian_signal,
    run_model,
    uniform_prior,
)


def default_panel_specs(*, tau: float = 0.5, k: float = 1.0) -> list[dict]:
    """
    Six panels for the thesis figure:
      rows — Uniform, Beta(8,2), Beta(2,8) priors
      cols — Gaussian noise (scale tau), binary signal
    """
    settings = ModelSettings(k=k, tau=tau)

    def _spec(prior, prior_label, prior_kwargs, signal_type, signal_label, s_nodes=None):
        signal = gaussian_signal if signal_type == "continuous" else binary_signal
        return {
            "prior": prior,
            "signal": signal,
            "prior_kwargs": prior_kwargs,
            "signal_type": signal_type,
            "s_nodes": s_nodes,
            "settings": settings,
            "title": f"{prior_label} prior, {signal_label}",
        }

    priors = [
        ("Uniform", uniform_prior, {}),
        (r"Beta$(8,2)$", beta_prior, {"a": 8, "b": 2}),
        (r"Beta$(2,8)$", beta_prior, {"a": 2, "b": 8}),
    ]
    signals = [
        (rf"continuous normal ($\tau={tau}$)", "continuous", None),
        ("discrete binary", "discrete", [0, 1]),
    ]

    panels = []
    letters = iter("abcdef")
    for prior_label, prior, pkw in priors:
        for signal_label, signal_type, s_nodes in signals:
            spec = _spec(prior, prior_label, pkw, signal_type, signal_label, s_nodes)
            spec["title"] = rf"({next(letters)}) {spec['title']}"
            panels.append(spec)
    return panels


def plot_decomposition(
    panel_specs: Sequence[dict],
    *,
    figsize: tuple[float, float] = (13, 14),
    save_path: Optional[str] = "output1.png",
    use_tex: bool = True,
    style: PlotStyle = DEFAULT_STYLE,
) -> plt.Figure:
    """Assemble the full 3×2 figure."""
    configure_plotting(use_tex=use_tex)

    n_rows = len(panel_specs) // 2
    fig, axs = plt.subplots(n_rows, 2, figsize=figsize)
    axs = np.atleast_2d(axs)

    settings = panel_specs[0].get("settings", ModelSettings())
    th_l, th_u = settings.theta_lower, settings.theta_upper

    legend_handles = None
    for i, spec in enumerate(panel_specs):
        row, col = divmod(i, 2)
        result = run_model(
            prior=spec["prior"],
            signal=spec["signal"],
            signal_type=spec["signal_type"],
            s_nodes=spec.get("s_nodes"),
            settings=spec.get("settings", ModelSettings()),
            prior_kwargs=spec.get("prior_kwargs", {}),
        )
        legend_handles = draw_welfare_panel(
            axs[row, col], result, spec["title"],
            show_ylabel=(col == 0), th_l=th_l, th_u=th_u,
            style=style, use_tex=use_tex,
        )

    fig.legend(
        legend_handles,
        [
            r"Baseline welfare",
            r"Expected welfare",
            r"Baseline local rent",
            r"Baseline virtual profit",
        ],
        loc="lower center", ncol=4, fontsize=11, frameon=False, bbox_to_anchor=(0.5, -0.01),
    )
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.06, hspace=0.38, wspace=0.22)
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate output1.png, the paper's welfare-decomposition figure.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("-o", "--output", default="output1.png", help="Output PNG path")
    parser.add_argument("--k", type=float, default=1.0, help="Cost parameter c(q)=(k/2)q^2")
    parser.add_argument("--tau", type=float, default=0.5, help="Gaussian signal noise scale")
    parser.add_argument("--no-tex", action="store_true", help="Disable LaTeX labels")
    parser.add_argument("--green-alpha", type=float, default=0.48, help="Green fill opacity")
    parser.add_argument("--red-alpha", type=float, default=0.44, help="Red fill opacity")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    style = PlotStyle(fill_alpha_green=args.green_alpha, fill_alpha_red=args.red_alpha)
    plot_decomposition(
        default_panel_specs(tau=args.tau, k=args.k),
        save_path=args.output,
        use_tex=not args.no_tex,
        style=style,
    )
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()

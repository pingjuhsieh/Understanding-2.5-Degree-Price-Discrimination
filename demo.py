#!/usr/bin/env python3
"""
Demo: run the solver and generate the thesis welfare figure.

Usage (from the simulation/ directory):
    python3 demo.py
    python3 demo.py --tau 0.9 --k 0.7 --no-tex
"""

from __future__ import annotations

import argparse

from figure2 import default_panel_specs, plot_figure2
from plot_welfare_figure import PlotStyle
from screening_model import ModelSettings, analyze


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Demo the screening model and save the welfare figure.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("-o", "--output", default="output1.png", help="Output PNG path")
    parser.add_argument("--k", type=float, default=1.0)
    parser.add_argument("--tau", type=float, default=0.5)
    parser.add_argument("--no-tex", action="store_true")
    parser.add_argument("--green-alpha", type=float, default=0.48)
    parser.add_argument("--red-alpha", type=float, default=0.44)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print("=== Screening model demo ===\n")
    print("Running one specification (Beta(8,2) prior + Gaussian signal)...")
    result = analyze(
        prior="beta",
        signal="gaussian",
        settings=ModelSettings(k=args.k, tau=args.tau),
        prior_kwargs={"a": 8, "b": 2},
    )
    for key, val in result.summary().items():
        print(f"  {key}: {val:.6f}")

    print(f"\nGenerating 3×2 figure → {args.output}")
    style = PlotStyle(fill_alpha_green=args.green_alpha, fill_alpha_red=args.red_alpha)
    plot_figure2(
        default_panel_specs(tau=args.tau, k=args.k),
        save_path=args.output,
        use_tex=not args.no_tex,
        style=style,
    )
    print("Done.")


if __name__ == "__main__":
    main()

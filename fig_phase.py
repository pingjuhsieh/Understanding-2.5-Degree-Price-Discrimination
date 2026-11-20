"""
Paper figure fig:phase, saved as phase_diagram.png.

Uniform prior on [lo, 1], Gaussian signal. Columns are firm profit, consumer
surplus, and welfare. The grid is cached in phase_diagram.txt.

    python3 fig_phase.py --from-cache
    python3 fig_phase.py
"""

from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from screening_model.settings import ModelSettings
from screening_model.solver import analyze


def shutdown_mass(lo: float, hi: float = 1.0) -> float:
    """Fraction of types with v^φ = 2θ - hi < 0 under uniform [lo, hi]."""
    cut = hi / 2.0
    if lo >= cut:
        return 0.0
    return (cut - lo) / (hi - lo)


def _cell(lo: float, tau: float) -> tuple[float, float, float]:
    cfg = ModelSettings(
        k=1.0,
        tau=float(tau),
        n_theta=200,
        n_s=200,
        theta_lower=float(lo),
        theta_upper=1.0,
    )
    sm = analyze("uniform", "gaussian", settings=cfg).summary()
    return (
        sm["total_welfare_change"],
        sm["agent_surplus_change"],
        sm["profit_change"],
    )


def _load_cache(path: str):
    raw = np.loadtxt(path)
    los = raw[0, 1:]
    n = (raw.shape[0] - 1) // 3
    block = raw[1:]
    taus = block[:n, 0]
    dW = block[:n, 1:]
    dU = block[n : 2 * n, 1:]
    dPi = block[2 * n : 3 * n, 1:]
    return los, taus, dW, dU, dPi


def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))
    cache = os.path.join(out_dir, "phase_diagram.txt")
    if "--from-cache" in sys.argv:
        los, taus, dW, dU, dPi = _load_cache(cache)
        print(f"loaded {cache}", flush=True)
        _render(out_dir, los, taus, dW, dU, dPi, write_singles=False)
        return
    # Denser near the shutdown threshold and at small tau, where color changes fast.
    los = np.unique(
        np.concatenate(
            [np.linspace(0.00, 0.42, 10), np.linspace(0.45, 0.70, 14)]
        )
    )
    taus = np.unique(
        np.concatenate(
            [np.linspace(0.06, 0.40, 12), np.linspace(0.45, 1.10, 9)]
        )
    )
    dW = np.zeros((len(taus), len(los)))
    dU = np.zeros_like(dW)
    dPi = np.zeros_like(dW)

    print(f"grid {len(los)} x {len(taus)} = {len(los) * len(taus)} cells", flush=True)
    jobs = [
        (i, j, float(lo), float(tau))
        for j, lo in enumerate(los)
        for i, tau in enumerate(taus)
    ]
    n_workers = min(8, os.cpu_count() or 1)
    print(f"evaluating with {n_workers} workers", flush=True)
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futures = {
            pool.submit(_cell, lo, tau): (i, j, lo, tau) for i, j, lo, tau in jobs
        }
        done = 0
        for fut in as_completed(futures):
            i, j, lo, tau = futures[fut]
            dW[i, j], dU[i, j], dPi[i, j] = fut.result()
            done += 1
            if done % 20 == 0 or done == len(jobs):
                print(
                    f"  {done}/{len(jobs)}  lo={lo:.2f} tau={tau:.2f} "
                    f"dW={dW[i, j]:+.5f} dU={dU[i, j]:+.5f} dPi={dPi[i, j]:+.5f}",
                    flush=True,
                )

    header = np.concatenate([[np.nan], los])
    stacked = np.vstack(
        [
            header,
            np.column_stack([taus, dW]),
            np.column_stack([taus, dU]),
            np.column_stack([taus, dPi]),
        ]
    )
    np.savetxt(os.path.join(out_dir, "phase_diagram.txt"), stacked, fmt="%.6f")
    _render(out_dir, los, taus, dW, dU, dPi, write_singles="--slides" in sys.argv)


def _render(out_dir, los, taus, dW, dU, dPi, *, write_singles: bool) -> None:
    from matplotlib.colors import TwoSlopeNorm
    from scipy.interpolate import RectBivariateSpline

    # \underline needs LaTeX; mathtext cannot parse it.
    plt.rcParams.update({"text.usetex": True, "font.size": 11})

    lo_f = np.linspace(float(los.min()), float(los.max()), 320)
    tau_f = np.linspace(float(taus.min()), float(taus.max()), 320)

    def _smooth(grid: np.ndarray) -> np.ndarray:
        return RectBivariateSpline(taus, los, grid, kx=3, ky=3, s=0)(tau_f, lo_f)

    # Explicit scales so a 10^{-4} tail does not claim half the colormap.
    # Firm losses below 10^{-3} are grid noise (the exact object is nonnegative).
    # Order: firm, consumer, welfare (as in the paper figure).
    panels = [
        (_smooth(dPi), r"$\Delta\Pi$", r"$\Delta\Pi=0$", (-0.006, 0.060), -1e-3, "Firm profit"),
        (_smooth(dU), r"$\Delta U$", r"$\Delta U=0$", (-0.040, 0.008), 0.0, "Consumer surplus"),
        (_smooth(dW), r"$\Delta W$", r"$\Delta W=0$", (-0.005, 0.02), 0.0, "Welfare"),
    ]

    # One scale for all three panels, wide enough for the largest loss and gain.
    shared = TwoSlopeNorm(vcenter=0.0, vmin=-0.04, vmax=0.06)
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.85), sharey=True)
    mesh = None
    for ax, (grid, _clabel, zlabel, _limits, contour_floor, title) in zip(axes, panels):
        mesh = ax.pcolormesh(
            lo_f,
            tau_f,
            grid,
            cmap="RdBu",
            norm=shared,
            shading="gouraud",
            rasterized=True,
        )
        if float(np.nanmin(grid)) < contour_floor and float(np.nanmax(grid)) > 0.0:
            cs = ax.contour(lo_f, tau_f, grid, levels=[0.0], colors="k", linewidths=1.1)
            # The welfare zero contour passes next to the dashed line at 0.5.
            manual = [(0.60, 0.18)] if title == "Welfare" else False
            ax.clabel(cs, fmt={0.0: zlabel}, fontsize=7, manual=manual)
        ax.axvline(0.5, color="k", ls="--", lw=1.0)
        ax.set_title(title, fontsize=11, pad=3)
        ax.set_xlabel(r"Lower bound $\underline{v}$")
        ax.set_xlim(float(los.min()), float(los.max()))
        ax.set_ylim(float(taus.max()), float(taus.min()))
        print(
            f"panel {title}: range [{float(np.min(grid)):+.5f}, {float(np.max(grid)):+.5f}]",
            flush=True,
        )
    axes[0].set_ylabel(r"Signal noise $\tau$ (smaller is more precise)")
    # Inside the panel, just above the x-axis, centered in each region.
    label_box = dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1.2)
    span = float(taus.max() - taus.min())
    y_text = float(taus.max()) - 0.07 * span
    axes[0].text(
        0.25,
        y_text,
        "baseline shutdown",
        fontsize=8,
        ha="center",
        va="bottom",
        color="0.15",
        bbox=label_box,
    )
    axes[0].text(
        0.60,
        y_text,
        "everyone served",
        fontsize=8,
        ha="center",
        va="bottom",
        color="0.15",
        bbox=label_box,
    )
    fig.subplots_adjust(left=0.06, right=0.88, bottom=0.16, top=0.90, wspace=0.16)
    cax = fig.add_axes([0.895, 0.16, 0.015, 0.74])
    cb = fig.colorbar(mesh, cax=cax)
    cb.set_label("Change from no segmentation", fontsize=9)
    cb.ax.tick_params(labelsize=8)
    path = os.path.join(out_dir, "phase_diagram.png")
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}", flush=True)

    if not write_singles:
        return

    # Old slide crops. Not used by the paper; written only with --slides.
    plt.rcParams.update({"text.usetex": False})
    slide_dir = os.path.join(out_dir, "deprecated")
    os.makedirs(slide_dir, exist_ok=True)
    singles = {
        "phase_diagram_firm.png": panels[0],
        "phase_diagram_consumer.png": panels[1],
    }
    for name, (grid, clabel, zlabel, limits, contour_floor, _title) in singles.items():
        vmin, vmax = limits
        fig, ax = plt.subplots(figsize=(7.4, 4.8))
        mesh = ax.pcolormesh(
            lo_f,
            tau_f,
            grid,
            cmap="RdBu",
            norm=TwoSlopeNorm(vcenter=0.0, vmin=vmin, vmax=vmax),
            shading="gouraud",
            rasterized=True,
        )
        if float(np.nanmin(grid)) < contour_floor and float(np.nanmax(grid)) > 0.0:
            cs = ax.contour(lo_f, tau_f, grid, levels=[0.0], colors="k", linewidths=1.4)
            ax.clabel(cs, fmt={0.0: zlabel}, fontsize=8)
        ax.axvline(0.5, color="k", ls="--", lw=1)
        ax.text(0.24, 1.05, "baseline shutdown", fontsize=8, ha="center")
        ax.text(0.62, 1.05, "everyone served", fontsize=8, ha="center")
        ax.set_xlabel(r"Lower bound $v_{\min}$ of the uniform prior")
        ax.set_ylabel(r"Signal noise $\tau$ (smaller is more precise)")
        ax.set_xlim(float(los.min()), float(los.max()))
        ax.set_ylim(float(taus.max()), float(taus.min()))
        cb = fig.colorbar(mesh, ax=ax)
        cb.set_label(clabel)
        fig.subplots_adjust(left=0.12, right=0.92, bottom=0.16, top=0.96)
        out = os.path.join(slide_dir, name)
        fig.savefig(out, dpi=200)
        plt.close(fig)
        print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()

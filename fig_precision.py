"""
Paper figure fig:precision, saved as precision.png.

Top row: welfare, consumer surplus, and profit as the normal score gets
noisier. Bottom row: the same changes on a single y-axis, with zeros aligned.
Also writes precision_numbers.txt for the uniform-[0,1] table checks.

    python3 fig_precision.py
    python3 fig_precision.py --figure-only
"""

from __future__ import annotations

import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from screening_model.settings import ModelSettings
from screening_model.solver import analyze


def _integrate(theta, f, values):
    dtheta = theta[1] - theta[0]
    return float(np.sum(values * f * dtheta))


def first_best(lo: float, hi: float, k: float = 1.0) -> float:
    """E[θ²]/(2k) for a uniform prior on [lo, hi]."""
    return (lo**2 + lo * hi + hi**2) / (6.0 * k)


def third_degree_three_intervals(k: float = 1.0) -> tuple[float, float, float]:
    """Posted quality on three equal intervals of uniform [0, 1].

    The firm sees which third contains θ and posts one contract. The marginal
    buyer on an interval [a, b] is θ* = max(a, 2b/3), and q = θ*/k. Returns
    ex ante welfare, consumer surplus, and profit.
    """
    total_w = total_u = total_pi = 0.0
    for i in range(3):
        a, b = i / 3.0, (i + 1) / 3.0
        length = b - a
        theta_star = max(a, (2.0 / 3.0) * b)
        q = theta_star / k
        buyer = (b - theta_star) / length
        profit = (theta_star * q - 0.5 * k * q * q) * buyer
        # Social surplus of buyers, uniform on [a, b].
        if buyer <= 0.0:
            welfare = 0.0
        else:
            mean_buyer = 0.5 * (theta_star + b)
            welfare = (mean_buyer * q - 0.5 * k * q * q) * buyer
        total_w += length * welfare
        total_pi += length * profit
        total_u += length * (welfare - profit)
    return total_w, total_u, total_pi


def sweep_tau(taus, lo=0.0, hi=1.0, n_theta=400, n_s=400):
    rows = []
    for tau in taus:
        cfg = ModelSettings(
            k=1.0,
            tau=float(tau),
            n_theta=n_theta,
            n_s=n_s,
            theta_lower=lo,
            theta_upper=hi,
        )
        res = analyze("uniform", "gaussian", settings=cfg)
        sm = res.summary()
        rows.append(
            {
                "tau": float(tau),
                "W": sm["total_welfare_signal"],
                "W0": sm["total_welfare_baseline"],
                "U": _integrate(res.theta, res.prior_density, res.as_signal),
                "U0": _integrate(res.theta, res.prior_density, res.as_baseline),
                "Pi": _integrate(res.theta, res.prior_density, res.pi_signal),
                "Pi0": _integrate(res.theta, res.prior_density, res.pi_baseline),
                "shut": sm["shutdown_threshold"],
            }
        )
        print(
            f"  [{lo:.2f},{hi:.2f}] tau={tau:5.3f}  W={rows[-1]['W']:.5f}  "
            f"U={rows[-1]['U']:.5f}  Pi={rows[-1]['Pi']:.5f}  "
            f"dW={rows[-1]['W']-rows[-1]['W0']:+.5f}",
            flush=True,
        )
    return rows


def _style_levels(ax, rows, fb, title):
    taus = [r["tau"] for r in rows]
    ax.plot(taus, [r["W"] for r in rows], "k-", lw=2, label="Welfare")
    ax.plot(taus, [r["U"] for r in rows], "b-", lw=1.8, label="Consumer surplus")
    ax.plot(taus, [r["Pi"] for r in rows], "r-", lw=1.8, label="Profit")
    ax.axhline(fb, color="gray", ls="--", lw=1, label="First best")
    ax.axhline(rows[-1]["W0"], color="k", ls=":", lw=1)
    ax.axhline(rows[-1]["U0"], color="b", ls=":", lw=1)
    ax.axhline(rows[-1]["Pi0"], color="r", ls=":", lw=1)
    ax.set_title(title)
    ax.set_xlim(taus[0], taus[-1])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _align_zeros(*axes_list, margin=0.08):
    """Place y=0 at the same relative height across all given axes."""
    spans = []
    fs = []
    for axis in axes_list:
        lo, hi = (float(v) for v in axis.dataLim.intervaly)
        lo = min(lo, 0.0)
        hi = max(hi, 0.0)
        if hi - lo < 1e-12:
            hi = lo + 1.0
        spans.append((lo, hi))
        fs.append(-lo / (hi - lo))

    f = min(max(max(fs), 0.02), 0.98)

    for axis, (lo, hi) in zip(axes_list, spans):
        span = max(hi / (1.0 - f), -lo / f) * (1.0 + margin)
        axis.set_ylim(-f * span, (1.0 - f) * span)


def _style_delta(ax, rows, title):
    taus = [r["tau"] for r in rows]
    dW = [r["W"] - r["W0"] for r in rows]
    dU = [r["U"] - r["U0"] for r in rows]
    dPi = [r["Pi"] - r["Pi0"] for r in rows]
    ax.plot(taus, dW, "k-", lw=2.2, label="Welfare")
    ax.plot(taus, dU, "b-", lw=1.8, label="Consumer surplus")
    ax.plot(taus, dPi, "r-", lw=1.8, label="Profit")
    ax.axhline(0.0, color="gray", ls=":", lw=1)
    ax.set_title(title)
    ax.set_xlim(taus[0], taus[-1])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))
    fb01 = first_best(0.0, 1.0)
    fb06 = first_best(0.6, 1.0)

    taus = np.array(
        [0.06, 0.08, 0.10, 0.12, 0.16, 0.20, 0.25, 0.30, 0.40, 0.50, 0.70, 1.00, 1.40]
    )

    print("=== precision sweep, uniform [0,1] ===", flush=True)
    rows01 = sweep_tau(taus, lo=0.0, hi=1.0)

    print("\n=== precision sweep, uniform [0.6,1] (no baseline shutdown) ===", flush=True)
    rows06 = sweep_tau(taus, lo=0.6, hi=1.0)

    plt.rcParams.update({
        "text.usetex": True,
        "font.size": 11,
    })
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.2), sharex=True)
    _style_levels(axes[0, 0], rows01, fb01, r"Uniform on $[0,1]$: levels")
    _style_levels(axes[0, 1], rows06, fb06, r"Uniform on $[0.6,1]$: levels")
    _style_delta(axes[1, 0], rows01, r"Uniform on $[0,1]$: change from no-signal")
    _style_delta(axes[1, 1], rows06, r"Uniform on $[0.6,1]$: change from no-signal")
    _align_zeros(axes[1, 0], axes[1, 1])

    axes[0, 0].set_ylabel("Ex ante surplus")
    axes[1, 0].set_ylabel("Change from no-signal")
    axes[1, 0].set_xlabel(r"Signal noise $\tau$ (smaller is more precise)")
    axes[1, 1].set_xlabel(r"Signal noise $\tau$ (smaller is more precise)")

    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 1.01),
        fontsize=10,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig_path = os.path.join(out_dir, "precision.png")
    fig.savefig(fig_path, dpi=160, bbox_inches="tight")
    print(f"wrote {fig_path}", flush=True)
    if "--figure-only" in sys.argv:
        return

    print("\n=== four regimes (n=700), uniform [0,1] ===", flush=True)
    cfg = ModelSettings(k=1.0, tau=0.5, n_theta=700, n_s=700)
    res = analyze("uniform", "gaussian", settings=cfg)
    sm = res.summary()
    W25 = sm["total_welfare_signal"]
    U25 = _integrate(res.theta, res.prior_density, res.as_signal)
    Pi25 = _integrate(res.theta, res.prior_density, res.pi_signal)
    W0 = sm["total_welfare_baseline"]
    U0 = _integrate(res.theta, res.prior_density, res.as_baseline)
    Pi0 = _integrate(res.theta, res.prior_density, res.pi_baseline)
    W3, U3, Pi3 = third_degree_three_intervals(k=1.0)

    cfg25 = ModelSettings(k=1.0, tau=0.25, n_theta=500, n_s=500)
    res25 = analyze("uniform", "gaussian", settings=cfg25)
    sm25 = res25.summary()
    U_fine = _integrate(res25.theta, res25.prior_density, res25.as_signal)
    W_fine = sm25["total_welfare_signal"]

    print(f"no signal:     W={W0:.4f}  U={U0:.4f}  Pi={Pi0:.4f}")
    print(f"2.5 tau=0.50:  W={W25:.4f}  U={U25:.4f}  Pi={Pi25:.4f}")
    print(f"2.5 tau=0.25:  W={W_fine:.4f}  U={U_fine:.4f}")
    print(f"3rd, 3 bins:   W={W3:.4f}  U={U3:.4f}  Pi={Pi3:.4f}")
    print(f"first best:    W={fb01:.4f}")

    scale = 100.0 / fb01
    print("\n=== $100 first-best scale ===")
    print(f"no signal: ${W0*scale:.1f}  rent ${U0*scale:.1f}  profit ${Pi0*scale:.1f}")
    print(f"tau=0.50:  ${W25*scale:.1f}  rent ${U25*scale:.1f}  profit ${Pi25*scale:.1f}")
    print(f"tau=0.25:  ${W_fine*scale:.1f}  rent ${U_fine*scale:.1f}")

    # trough of the no-shutdown panel, for the tex caption
    i_min = int(np.argmin([r["W"] for r in rows06]))
    trough = rows06[i_min]

    sidecar = os.path.join(out_dir, "precision_numbers.txt")
    with open(sidecar, "w") as f:
        f.write(f"W0={W0:.6f} U0={U0:.6f} Pi0={Pi0:.6f}\n")
        f.write(f"W25={W25:.6f} U25={U25:.6f} Pi25={Pi25:.6f}\n")
        f.write(f"W3={W3:.6f} U3={U3:.6f} Pi3={Pi3:.6f}\n")
        f.write(f"W_fine={W_fine:.6f} U_fine={U_fine:.6f}\n")
        f.write(f"scale W0$={W0*scale:.2f} U0$={U0*scale:.2f} Pi0$={Pi0*scale:.2f}\n")
        f.write(f"scale W25$={W25*scale:.2f} U25$={U25*scale:.2f} Pi25$={Pi25*scale:.2f}\n")
        f.write(f"scale Wfine$={W_fine*scale:.2f} Ufine$={U_fine*scale:.2f}\n")
        f.write(
            f"noshut W0={rows06[-1]['W0']:.6f} trough_tau={trough['tau']:.3f} "
            f"trough_W={trough['W']:.6f} dW={trough['W']-rows06[-1]['W0']:+.6f}\n"
        )
    print(f"wrote {sidecar}")


if __name__ == "__main__":
    main()
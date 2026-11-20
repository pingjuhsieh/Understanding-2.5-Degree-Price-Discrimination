"""
Optimal segmentation under nonlinear pricing, following
Bergemann, Heumann and Wang (2026), "Screening and Segmenting: A Consumer
Surplus Perspective", Cowles Foundation DP 2498R1.

Given any aggregate market F* on [lo, hi] and any convex cost c, the module
solves the designer's problem

    max_sigma  int U(m) + lam * S(m) dsigma(m),       lam >= -1,

through their reduction (Theorem 1, Proposition 6, Theorem 3):

    max_{h majorized by h*}  int w(v, h(v)) dF*(v),
    w(v, h) = h Q(v-h) + lam * (v Q(v-h) - c(Q(v-h))),
    h majorized by h*  <=>  int_v^hi (h*(t) - h(t)) dF*(t) >= 0 for all v.

Every optimum is a uniform segmentation: a value v has the same inverse
hazard h(v), hence the same quality Q(v - h(v)), in every segment containing
it. Surplus therefore integrates against F* directly.

Two solvers:
  * `solve_convex`  closed form of Proposition 3, h = hbar_lam below the
    crossing with h*, h = h* above. Valid with log-concave demand and supply.
  * `solve_numeric` the majorization-constrained program on a grid. Valid
    under (A.19)-(A.20) without log-concavity, so it allows dilution.

`convex_segmentation` builds the nested segments [t, hi] of Theorem 2 and the
distribution of their lower endpoints t.

Not included in the paper. Writes bhw_segmentation.png and
bhw_segmentation_numbers.txt, a check of the Bergemann–Heumann–Wang frontier.

Run from simulation/:
    python3 bhw_segmentation.py
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy import optimize, stats

Array = np.ndarray


# ---------------------------------------------------------------------------
# Primitives
# ---------------------------------------------------------------------------


@dataclass
class Cost:
    """Convex cost c with supply Q = (c')^{-1} on x > 0 and Q = 0 otherwise."""

    name: str
    c: Callable[[Array], Array]
    Q: Callable[[Array], Array]
    dQ: Callable[[Array], Array]

    @staticmethod
    def quadratic(k: float = 1.0) -> "Cost":
        return Cost(
            name=f"quadratic k={k:g}",
            c=lambda q: 0.5 * k * q**2,
            Q=lambda x: np.maximum(x, 0.0) / k,
            dQ=lambda x: np.where(x >= 0, 1.0 / k, 0.0),
        )

    @staticmethod
    def isoelastic(gamma: float) -> "Cost":
        """c(q) = q^gamma / gamma, gamma > 1. gamma = 2 is quadratic with k = 1."""
        a = 1.0 / (gamma - 1.0)

        def Q(x):
            return np.where(x > 0, np.maximum(x, 0.0) ** a, 0.0)

        def dQ(x):
            xp = np.maximum(x, 1e-300)
            return np.where(x > 0, a * xp ** (a - 1.0), 0.0)

        return Cost(name=f"isoelastic gamma={gamma:g}", c=lambda q: q**gamma / gamma, Q=Q, dQ=dQ)


@dataclass
class Market:
    """Aggregate market F* with density `pdf` and cdf `cdf` on [lo, hi]."""

    name: str
    pdf: Callable[[Array], Array]
    cdf: Callable[[Array], Array]
    lo: float
    hi: float
    n: int = 2000
    v: Array = field(init=False)
    f: Array = field(init=False)
    dv: float = field(init=False)
    h_star: Array = field(init=False)

    def __post_init__(self):
        self.dv = (self.hi - self.lo) / self.n
        self.v = self.lo + (np.arange(self.n) + 0.5) * self.dv
        mass = self.cdf(np.array(self.hi)) - self.cdf(np.array(self.lo))
        f = self.pdf(self.v) / mass
        F = (self.cdf(self.v) - self.cdf(np.array(self.lo))) / mass
        self.f = f / (f.sum() * self.dv)
        self.h_star = (1.0 - F) / np.maximum(f, 1e-300)

    @staticmethod
    def uniform(lo: float = 0.0, hi: float = 1.0, n: int = 2000) -> "Market":
        d = stats.uniform(loc=lo, scale=hi - lo)
        return Market(f"Uniform[{lo:g},{hi:g}]", d.pdf, d.cdf, lo, hi, n)

    @staticmethod
    def beta(a: float, b: float, n: int = 2000) -> "Market":
        d = stats.beta(a, b)
        return Market(f"Beta({a:g},{b:g})", d.pdf, d.cdf, 0.0, 1.0, n)

    @staticmethod
    def truncnorm(mu: float, sd: float, lo: float = 0.0, hi: float = 1.0, n: int = 2000) -> "Market":
        d = stats.norm(mu, sd)
        return Market(f"N({mu:g},{sd:g}^2) on [{lo:g},{hi:g}]", d.pdf, d.cdf, lo, hi, n)

    @staticmethod
    def mixture(parts, weights, lo: float = 0.0, hi: float = 1.0, n: int = 2000, name: str = "mixture") -> "Market":
        """Mixture of scipy frozen distributions, truncated to [lo, hi]."""
        w = np.asarray(weights, float) / np.sum(weights)
        return Market(
            name,
            lambda x: sum(wi * p.pdf(x) for wi, p in zip(w, parts)),
            lambda x: sum(wi * p.cdf(x) for wi, p in zip(w, parts)),
            lo, hi, n,
        )

    def integrate(self, y: Array) -> float:
        return float(np.sum(y * self.f) * self.dv)

    def is_regular(self, h: Array | None = None) -> bool:
        h = self.h_star if h is None else h
        return bool(np.all(np.diff(self.v - h) >= -1e-9))

    def is_log_concave(self) -> bool:
        """Monotone inverse hazard rate, (26) in BHW."""
        return bool(np.all(np.diff(self.h_star) <= 1e-9))


# ---------------------------------------------------------------------------
# Objective
# ---------------------------------------------------------------------------


def w(v: Array, h: Array, cost: Cost, lam: float) -> Array:
    """Local objective (42): information rent plus lam times social surplus."""
    q = cost.Q(v - h)
    return h * q + lam * (v * q - cost.c(q))


def dw_dh(v: Array, h: Array, cost: Cost, lam: float) -> Array:
    """Q(x) - (1 + lam) h Q'(x), x = v - h, using c'(Q(x)) = x when x > 0."""
    x = v - h
    return cost.Q(x) - (1.0 + lam) * h * cost.dQ(x)


def hbar(v: Array, cost: Cost, lam: float) -> Array:
    """Pointwise maximizer of w(v, .) on [0, v]. Quadratic cost: v / (2 + lam)."""
    vp = np.maximum(v, 0.0)
    lo, hi = np.zeros_like(vp), vp.copy()
    # dw/dh is decreasing in h on [0, v] when Q is log-concave, so bisect.
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        up = dw_dh(vp, mid, cost, lam) > 0
        lo = np.where(up, mid, lo)
        hi = np.where(up, hi, mid)
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------------------
# Solvers
# ---------------------------------------------------------------------------


@dataclass
class Solution:
    market: Market
    cost: Cost
    lam: float
    h: Array
    method: str

    @property
    def q(self) -> Array:
        return self.cost.Q(self.market.v - self.h)

    @property
    def U(self) -> float:
        return self.market.integrate(self.h * self.q)

    @property
    def W(self) -> float:
        v, q = self.market.v, self.q
        return self.market.integrate(v * q - self.cost.c(q))

    @property
    def Pi(self) -> float:
        return self.W - self.U

    def slack(self) -> Array:
        """E_h(v) = int_v^hi (h* - h) dF*, (19). Nonnegative iff feasible."""
        m = self.market
        x = (m.h_star - self.h) * m.f * m.dv
        return np.cumsum(x[::-1])[::-1]

    def summary(self) -> dict:
        return {"lam": self.lam, "W": self.W, "U": self.U, "Pi": self.Pi, "method": self.method}


def no_segmentation(market: Market, cost: Cost) -> Solution:
    if not market.is_regular():
        raise ValueError("aggregate market is irregular; ironing not implemented")
    h = np.minimum(market.h_star, np.maximum(market.v, 0.0))
    return Solution(market, cost, -1.0, h, "none")


def first_degree(market: Market, cost: Cost) -> Solution:
    return Solution(market, cost, np.inf, np.zeros_like(market.v), "perfect revelation")


def solve_convex(market: Market, cost: Cost, lam: float = 0.0) -> Solution:
    """Proposition 3: h = min(hbar_lam, h*) under single crossing."""
    if np.isinf(lam):
        return first_degree(market, cost)
    hb = hbar(market.v, cost, lam)
    if not market.is_log_concave():
        raise ValueError("h* is not monotone; use solve_numeric")
    if np.any(np.diff(hb) < -1e-9):
        raise ValueError("hbar is not increasing (supply not log-concave); use solve_numeric")
    h = np.minimum(hb, market.h_star)
    return Solution(market, cost, lam, h, "convex closed form")


def solve_numeric(market: Market, cost: Cost, lam: float = 0.0, n_opt: int = 200) -> Solution:
    """Majorization-constrained program (43) on a coarse grid, then interpolated.

    Restricting h to [0, max(v, 0)] is without loss: w(v, h) = 0 for h >= v,
    and a lower h only adds slack.
    """
    if np.isinf(lam):
        return first_degree(market, cost)
    coarse = Market(market.name, market.pdf, market.cdf, market.lo, market.hi, n_opt)
    v, f, dv, hs = coarse.v, coarse.f, coarse.dv, coarse.h_star
    wt = f * dv * n_opt
    ub = np.maximum(v, 0.0)

    def obj(h):
        return -float(np.sum(w(v, h, cost, lam) * wt))

    def jac(h):
        return -dw_dh(v, h, cost, lam) * wt

    # Suffix sums: A @ h = int_v^hi h dF*.
    A = np.triu(np.ones((n_opt, n_opt))) * wt[None, :]
    b = A @ hs
    cons = {"type": "ineq", "fun": lambda h: b - A @ h, "jac": lambda h: -A}
    h0 = 0.5 * np.minimum(hs, ub)
    res = optimize.minimize(
        obj, h0, jac=jac, bounds=list(zip(np.zeros(n_opt), ub)),
        constraints=[cons], method="SLSQP",
        options={"maxiter": 1000, "ftol": 1e-14},
    )
    h = np.interp(market.v, v, res.x)
    return Solution(market, cost, lam, h, f"numeric ({res.message.split('.')[0]})")


def frontier(market: Market, cost: Cost, lams=None, solver=solve_convex) -> list[Solution]:
    """Pareto frontier of Proposition 6: lam = -1 is no segmentation, lam -> inf first degree."""
    if lams is None:
        lams = np.concatenate([np.linspace(-1.0, 0.0, 11), np.geomspace(0.05, 200.0, 60)])
    out = [no_segmentation(market, cost)]
    out += [solver(market, cost, float(l)) for l in lams if l > -1.0]
    out.append(first_degree(market, cost))
    return out


# ---------------------------------------------------------------------------
# Implementation: convex segmentation of Theorem 2
# ---------------------------------------------------------------------------


@dataclass
class ConvexSegmentation:
    """Segments [t, hi], t ~ G, each with inverse hazard h on its support.

    A segment starting at t has survival exp(-int_t^v 1/h) and density
    survival / h. Mixing them reproduces f* iff G has density (f h)' + f
    on (lo, hi) and an atom f(lo) h(lo) at lo.
    """

    solution: Solution
    g: Array
    atom: float

    @property
    def market(self) -> Market:
        return self.solution.market

    def _cum_inv_h(self) -> Array:
        if not hasattr(self, "_cum"):
            m, h = self.market, self.solution.h
            inv = np.where(h > 0, 1.0 / np.maximum(h, 1e-300), np.inf)
            self._cum = np.concatenate([[0.0], np.cumsum(0.5 * (inv[1:] + inv[:-1]) * m.dv)])
        return self._cum

    def segment_density(self, t: float) -> Array:
        m, h = self.market, self.solution.h
        cum = self._cum_inv_h()
        i0 = int(np.searchsorted(m.v, t))
        out = np.zeros_like(m.v)
        if i0 >= m.n:
            return out
        surv = np.exp(-(cum[i0:] - cum[i0]))
        out[i0:] = surv / np.maximum(h[i0:], 1e-300)
        out[~np.isfinite(out)] = 0.0
        return out

    def mixture_error(self, stride: int = 1) -> float:
        """sup |int f_t dG(t) - f*| on the grid, a check of the construction."""
        m = self.market
        idx = np.arange(0, m.n, stride)
        mix = self.atom * self.segment_density(m.lo)
        for i in idx:
            if self.g[i] > 0:
                mix += self.g[i] * m.dv * stride * self.segment_density(m.v[i])
        inner = slice(m.n // 20, m.n - m.n // 20)
        return float(np.max(np.abs(mix[inner] - m.f[inner])))


def convex_segmentation(sol: Solution) -> ConvexSegmentation:
    m = sol.market
    fh = m.f * sol.h
    g = np.gradient(fh, m.v) + m.f
    if np.min(g) < -1e-3 * np.max(np.abs(g)):
        raise ValueError("G would need negative mass: the optimum uses dilution, not convex segments")
    return ConvexSegmentation(sol, np.maximum(g, 0.0), float(fh[0]))


# ---------------------------------------------------------------------------
# Demo and checks
# ---------------------------------------------------------------------------


def _row(name, s):
    return f"{name:<34} {s.W:9.5f} {s.U:9.5f} {s.Pi:9.5f}"


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = os.path.dirname(os.path.abspath(__file__))
    lines = []
    cost = Cost.quadratic(1.0)

    # 1. Uniform [0,1], quadratic: closed forms 1/8, 1/24, 1/12 and 4/27, 1/18, 5/54.
    mk = Market.uniform(0.0, 1.0, n=4000)
    base = no_segmentation(mk, cost)
    cs = solve_convex(mk, cost, 0.0)
    num = solve_numeric(mk, cost, 0.0)
    seg = convex_segmentation(cs)
    lines += [
        f"Market {mk.name}, cost {cost.name}",
        f"{'':<34} {'W':>9} {'U':>9} {'Pi':>9}",
        _row("No segmentation", base),
        _row("Consumer-optimal, closed form", cs),
        _row("Consumer-optimal, numeric", num),
        _row("First degree", first_degree(mk, cost)),
        f"exact: none 1/8={1/8:.5f} 1/24={1/24:.5f} 1/12={1/12:.5f}; "
        f"optimum 4/27={4/27:.5f} 1/18={1/18:.5f} 5/54={5/54:.5f}",
        f"gains: dW={cs.W-base.W:+.5f} (5/216={5/216:.5f})  dU={cs.U-base.U:+.5f} (1/72={1/72:.5f})  "
        f"dPi={cs.Pi-base.Pi:+.5f} (1/108={1/108:.5f})",
        f"max |h_closed - h_numeric| = {np.max(np.abs(cs.h-num.h)):.2e},  min slack = {cs.slack().min():.2e}",
        f"lower endpoints G: atom at lo = {seg.atom:.4f}, density on (0,2/3) = "
        f"{np.median(seg.g[mk.v < 0.6]):.4f} (theory 3/2), mass above 2/3 = "
        f"{np.sum(seg.g[mk.v > 2/3 + 0.01]) * mk.dv:.2e}",
        f"mixture check sup|mix - f*| on [0.05,0.95] = {seg.mixture_error():.2e}",
        "",
    ]

    # 2. Other priors and costs: closed form against numeric.
    cases = [
        (Market.beta(2, 2), cost),
        (Market.truncnorm(0.5, 0.2), cost),
        (Market.uniform(0.6, 1.0), cost),
        (Market.uniform(0.0, 1.0), Cost.isoelastic(3.0)),
    ]
    lines.append(f"{'Market / cost':<44} {'dW':>9} {'dU':>9} {'dPi':>9}  closed-vs-numeric dU")
    for m, c in cases:
        b0, s1, s2 = no_segmentation(m, c), solve_convex(m, c, 0.0), solve_numeric(m, c, 0.0)
        lines.append(
            f"{m.name + ', ' + c.name:<44} {s1.W-b0.W:+9.5f} {s1.U-b0.U:+9.5f} {s1.Pi-b0.Pi:+9.5f}  "
            f"{abs(s1.U - s2.U):.1e}"
        )

    # 3. A bimodal prior that is not log-concave: only the numeric solver applies.
    bim = Market.mixture([stats.norm(0.3, 0.15), stats.norm(0.75, 0.15)], [0.5, 0.5], name="bimodal")
    if bim.is_regular():
        b0, s2 = no_segmentation(bim, cost), solve_numeric(bim, cost, 0.0)
        dil = bool(np.any(s2.h > bim.h_star + 1e-4))
        lines.append(
            f"{'bimodal (not log-concave), ' + cost.name:<44} {s2.W-b0.W:+9.5f} {s2.U-b0.U:+9.5f} "
            f"{s2.Pi-b0.Pi:+9.5f}  dilution used: {dil}"
        )
    else:
        lines.append("bimodal prior is irregular; skipped")

    text = "\n".join(lines) + "\n"
    print(text)
    with open(os.path.join(out_dir, "bhw_segmentation_numbers.txt"), "w") as fh:
        fh.write(text)

    # Figure: h, q, lower-endpoint density, Pareto frontier for uniform [0,1].
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    v = mk.v
    ax[0].plot(v, mk.h_star, "k--", lw=1.2, label=r"$h^*$")
    for lam, col in ((0.0, "#1b7f4e"), (2.0, "#1d4e89"), (10.0, "#9a3412")):
        s = solve_convex(mk, cost, lam)
        ax[0].plot(v, s.h, color=col, lw=1.8, label=rf"$h$, $\lambda={lam:g}$")
        ax[1].plot(v, s.q, color=col, lw=1.8, label=rf"$\lambda={lam:g}$")
    ax[1].plot(v, base.q, "k--", lw=1.2, label="no segmentation")
    ax[1].plot(v, v, ":", color="0.5", lw=1.0, label="efficient")
    ax[0].set_title("Inverse hazard rate")
    ax[1].set_title("Quality")
    for a in ax[:2]:
        a.set_xlabel(r"$v$")
        a.legend(frameon=False, fontsize=8)

    fr = frontier(mk, cost)
    ax[2].plot([s.U for s in fr], [s.Pi for s in fr], "k-", lw=2)
    ax[2].scatter([base.U], [base.Pi], color="k", zorder=3, label="no segmentation")
    ax[2].scatter([cs.U], [cs.Pi], color="#1b7f4e", marker="s", zorder=3, label=r"consumer-optimal ($\lambda=0$)")
    ax[2].set_xlabel("Consumer surplus")
    ax[2].set_ylabel("Profit")
    ax[2].set_title(r"Pareto frontier, uniform $[0,1]$, $c=q^2/2$")
    ax[2].legend(frameon=False, fontsize=8)
    for a in ax:
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)
    fig.tight_layout()
    path = os.path.join(out_dir, "bhw_segmentation.png")
    fig.savefig(path, dpi=160)
    print("wrote", path)


if __name__ == "__main__":
    main()

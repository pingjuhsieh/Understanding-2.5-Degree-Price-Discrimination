# Simulation — 2.5-degree price discrimination

Numerical implementation for the screening model in *Understanding 2.5-Degree Price Discrimination: Imperfect Signals, Pricing, and Welfare* (Ping-Ju Hsieh, Toulouse School of Economics).

The monopolist observes an imperfect public signal about the agent's type and offers a nonlinear menu. The code computes baseline (no-signal) and signal-expected virtual welfare, agent surplus, and principal profit.

---

## Files

| File | Purpose |
|------|---------|
| `screening_model.py` | **Core solver** — run the model with your prior, signal, and cost parameter. No plotting. |
| `plot_welfare_figure.py` | Builds the thesis Figure 2 (3×2 panel) and saves `output1.png`. |
| `plot.ipynb` | Interactive notebook: run the model and regenerate the figure. |
| `numerical_analysis.py` | Backward-compatible re-exports of the two modules above. |
| `requirements.txt` | Python dependencies. |

---

## Setup

Requires **Python 3.10+**.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

For LaTeX labels in figures (optional), a TeX distribution must be on your `PATH` (e.g. MacTeX). If LaTeX is unavailable, set `use_tex=False` when plotting.

---

## Quick start — run the model

### Built-in prior and signal

```python
from screening_model import ModelSettings, analyze

result = analyze(
    prior="beta",              # "uniform" or "beta"
    signal="gaussian",         # "gaussian" or "binary"
    settings=ModelSettings(k=1.0, tau=0.5),
    prior_kwargs={"a": 8, "b": 2},
)

print(result.summary())
```

### Custom prior and signal

Your functions must match these signatures:

```python
def my_prior(theta, lower, upper, **kwargs) -> np.ndarray:
    """Prior density f(theta) on [lower, upper]. Same shape as theta."""

def my_signal(s, theta, tau=0.5, **kwargs) -> np.ndarray:
    """Signal likelihood pi(s | theta). Same shape as broadcast (s, theta)."""
```

```python
from screening_model import ModelSettings, run_model

result = run_model(
    prior=my_prior,
    signal=my_signal,
    signal_type="continuous",   # or "discrete"
    s_nodes=[0, 1],             # required if signal_type="discrete"
    settings=ModelSettings(
        k=1.0,                  # cost c(q) = (k/2) q^2
        tau=0.5,                # noise scale (Gaussian signal)
        theta_lower=0.0,
        theta_upper=1.0,
        n_theta=400,
        n_s=600,
    ),
)
```

Run the built-in examples from the terminal:

```bash
python3 screening_model.py
```

---

## Model parameters (`ModelSettings`)

| Parameter | Meaning | Default |
|-----------|---------|---------|
| `k` | Cost parameter in \(c(q) = \frac{k}{2} q^2\) | `1.0` |
| `theta_lower`, `theta_upper` | Support of type \(\theta\) | `0.0`, `1.0` |
| `tau` | Gaussian noise scale (\(\sigma = \theta + \mathcal{N}(0,\tau^2)\)) | `0.5` |
| `n_theta` | Grid points for types | `400` |
| `n_s` | Grid points for continuous signals | `600` |

Utility is \(U(\theta,q,T) = \theta q - T\). The solver returns virtual total welfare \(W\), virtual agent surplus \(\widetilde{AS} = H q\), and virtual profit \(\widetilde{\Pi} = \frac{k}{2} q^2\), matching the thesis notation.

---

## Output (`ModelResults`)

Pointwise arrays on the type grid:

- `w_baseline`, `w_signal` — \(W^\phi(\theta)\) and \(\mathbb{E}[W^\sigma \mid \theta]\)
- `as_baseline`, `as_signal` — virtual agent surplus
- `pi_baseline`, `pi_signal` — virtual principal profit
- `shutdown_threshold` — lowest type served under the prior

Aggregate statistics via `result.summary()`:

- `total_welfare_change`
- `agent_surplus_change`, `profit_change`
- `expansion_dividend_area`, `variance_penalty_area`

---

## Generate Figure 2

From this directory (repository root):

```bash
python3 plot_welfare_figure.py
```

This writes `output1.png` (3×2 panel: Uniform / Beta(8,2) / Beta(2,8) × Gaussian / binary signal).

### Customize the figure

```python
from plot_welfare_figure import (
    PlotStyle,
    default_figure2_specs,
    plot_figure2_panels,
)

style = PlotStyle(
    fill_alpha_green=0.48,   # stronger green shading
    fill_alpha_red=0.44,     # stronger red shading
    label_fontsize=12,
)

plot_figure2_panels(
    default_figure2_specs(tau=0.5, k=1.0),
    save_path="output1.png",
    use_tex=True,
    style=style,
)
```

Or open `plot.ipynb` in Jupyter and run all cells.

---

## Built-in priors and signals

**Priors**

- `uniform_prior` — uniform on \([\underline\theta, \bar\theta]\)
- `beta_prior(theta, lower, upper, a=8, b=2)` — Beta\((a,b)\) scaled to the type interval

**Signals**

- `gaussian_signal` — \(s = \theta + \varepsilon\), \(\varepsilon \sim \mathcal{N}(0, \tau^2)\)
- `binary_signal` — \(P(s=1\mid\theta) = \theta\), \(P(s=0\mid\theta) = 1-\theta\) (types in \([0,1]\))

---

## Citation

If you use this code, please cite the thesis:

> Hsieh, P.-J. (2025). *Understanding 2.5-Degree Price Discrimination: Imperfect Signals, Pricing, and Welfare*. Master 1 Thesis, Toulouse School of Economics.

---

## License

See the LICENSE file in the repository root (if provided).

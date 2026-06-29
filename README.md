# Understanding 2.5-Degree Price Discrimination — Simulation

Numerical code for the screening model in the thesis *Understanding 2.5-Degree Price Discrimination: Imperfect Signals, Pricing, and Welfare* (Ping-Ju Hsieh, Toulouse School of Economics).

A monopolist observes an **imperfect public signal** about the agent's type and offers a **nonlinear menu**. The solver computes baseline and signal-expected **virtual welfare**, **agent surplus**, and **principal profit**.

---

## Clone and install

```bash
git clone https://github.com/pingjuhsieh/Understanding-2.5-Degree-Price-Discrimination.git
cd Understanding-2.5-Degree-Price-Discrimination

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Requires **Python 3.10+**, `numpy`, `scipy`, and `matplotlib`.

---

## Files

| File | Description |
|------|-------------|
| `screening_model.py` | **Main module** — plug in your prior, signal, and cost parameter `k`. |
| `plot_welfare_figure.py` | Plot a 3×2 welfare figure and save `output1.png` locally. |
| `plot.ipynb` | Jupyter notebook with the same workflow. |
| `requirements.txt` | Dependencies. |

---

## Quick start

### Built-in prior and signal

```python
from screening_model import ModelSettings, analyze

result = analyze(
    prior="uniform",       # "uniform" or "beta"
    signal="gaussian",     # "gaussian" or "binary"
    settings=ModelSettings(k=1.0, tau=0.5),
    prior_kwargs={"a": 8, "b": 2},   # only for prior="beta"
)

print(result.summary())
```

Or from the terminal:

```bash
python3 screening_model.py
```

### Custom prior and signal

Provide your own density and likelihood. Both functions must return arrays of the same shape as their inputs.

```python
import numpy as np
from screening_model import ModelSettings, run_model

def my_prior(theta, lower, upper, **kwargs):
    # Prior density f(theta) on [lower, upper]
    ...

def my_signal(s, theta, tau=0.5, **kwargs):
    # Signal likelihood pi(s | theta)
    ...

result = run_model(
    prior=my_prior,
    signal=my_signal,
    signal_type="continuous",   # or "discrete"
    s_nodes=[0, 1],             # required when signal_type="discrete"
    settings=ModelSettings(k=1.0, tau=0.5),
)
```

---

## Model (`ModelSettings`)

| Field | Meaning | Default |
|-------|---------|---------|
| `k` | Cost parameter: c(q) = (k/2) q² | `1.0` |
| `theta_lower`, `theta_upper` | Type support | `0.0`, `1.0` |
| `tau` | Gaussian noise scale: s = θ + N(0, τ²) | `0.5` |
| `n_theta` | Grid points for types | `400` |
| `n_s` | Grid points for continuous signals | `600` |

**Preferences:** U(θ, q, T) = θq − T.

**Outputs (virtual objects, matching the thesis):**

- Total welfare W
- Agent surplus AS = H(θ|σ) · q
- Principal profit Π = (k/2) q²

---

## Results (`ModelResults`)

**Pointwise arrays** (over the type grid θ):

| Attribute | Meaning |
|-----------|---------|
| `w_baseline`, `w_signal` | W^φ(θ) and E[W^σ \| θ] |
| `as_baseline`, `as_signal` | Virtual agent surplus |
| `pi_baseline`, `pi_signal` | Virtual principal profit |
| `shutdown_threshold` | Lowest type served under the prior |

**Aggregate statistics:** call `result.summary()` for ex ante totals weighted by f(θ), including `total_welfare_change`, `agent_surplus_change`, `profit_change`, `expansion_dividend_area`, and `variance_penalty_area`.

---

## Plotting

```bash
python3 plot_welfare_figure.py
```

This creates `output1.png` locally (not tracked in git). The default figure uses three priors (Uniform, Beta(8,2), Beta(2,8)) and two signals (Gaussian noise, binary).

To customize styling:

```python
from plot_welfare_figure import PlotStyle, default_figure2_specs, plot_figure2_panels

style = PlotStyle(fill_alpha_green=0.48, fill_alpha_red=0.44)
plot_figure2_panels(
    default_figure2_specs(tau=0.5, k=1.0),
    save_path="output1.png",
    use_tex=True,    # set False if LaTeX is not installed
    style=style,
)
```

---

## Built-in priors and signals

**Priors**

- `uniform_prior` — uniform on [θ_lower, θ_upper]
- `beta_prior(..., a=8, b=2)` — Beta(a, b) scaled to the type interval

**Signals**

- `gaussian_signal` — s = θ + ε, ε ~ N(0, τ²)
- `binary_signal` — P(s=1|θ) = θ, P(s=0|θ) = 1 − θ (types in [0, 1])

---

## Citation

> Hsieh, P.-J. (2025). *Understanding 2.5-Degree Price Discrimination: Imperfect Signals, Pricing, and Welfare*. Master 1 Thesis, Toulouse School of Economics.

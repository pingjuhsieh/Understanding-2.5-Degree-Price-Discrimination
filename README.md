# Understanding 2.5-Degree Price Discrimination — Simulation

Numerical code for the screening model in the thesis *Understanding 2.5-Degree Price Discrimination: Imperfect Signals, Pricing, and Welfare* (Ping-Ju Hsieh, Toulouse School of Economics).

---

## Setup

```bash
git clone https://github.com/pingjuhsieh/Understanding-2.5-Degree-Price-Discrimination.git
cd Understanding-2.5-Degree-Price-Discrimination

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Requires **Python 3.10+**, NumPy, SciPy, and Matplotlib.

---

## Project layout

```
simulation/
├── screening_model/          # Core package (solver only)
│   ├── preferences.py        # Agent utility & principal cost
│   ├── settings.py           # ModelSettings
│   ├── priors.py / signals.py
│   ├── solver.py             # run_model(), analyze()
│   └── results.py
├── plot_welfare_figure.py    # Draw one welfare panel
├── figure2.py                # Thesis 3×2 figure (six panels)
├── demo.py                   # Quick demo: summary + figure
└── requirements.txt
```

| File | Role |
|------|------|
| `screening_model/` | Economics + numerics |
| `plot_welfare_figure.py` | Single-panel plotting primitives |
| `figure2.py` | Assemble and save the 3×2 thesis figure |
| `demo.py` | One-command demo |

---

## Command line

Run from the `simulation/` directory.

```bash
# Demo: print summary statistics + save output1.png
python3 demo.py

# Generate the thesis figure only
python3 figure2.py

# Adjust parameters
python3 demo.py --tau 0.9 --k 0.7 --no-tex
python3 figure2.py --green-alpha 0.60 --red-alpha 0.55 -o my_figure.png
python3 figure2.py --help
```

| Flag | Meaning | Default |
|------|---------|---------|
| `--k` | Cost parameter \(c(q)=\frac{k}{2}q^2\) | `1.0` |
| `--tau` | Gaussian noise scale | `0.5` |
| `-o`, `--output` | Output PNG | `output1.png` |
| `--no-tex` | Skip LaTeX labels | off |
| `--green-alpha` / `--red-alpha` | Shading opacity | `0.48` / `0.44` |

---

## Python API

### Solver

```python
from screening_model import ModelSettings, analyze

result = analyze(
    prior="uniform",
    signal="gaussian",
    settings=ModelSettings(k=1.0, tau=0.5),
)
print(result.summary())
```

### Custom utility and cost

```python
from screening_model import LinearQuadraticPreferences, run_model, uniform_prior, gaussian_signal

result = run_model(
    prior=uniform_prior,
    signal=gaussian_signal,
    preferences=LinearQuadraticPreferences(k=0.7),
    settings=ModelSettings(tau=0.6),
)
```

### One panel

```python
import matplotlib.pyplot as plt
from screening_model import analyze, ModelSettings
from plot_welfare_figure import configure_plotting, draw_welfare_panel

result = analyze(prior="uniform", signal="gaussian", settings=ModelSettings())
configure_plotting(use_tex=False)
fig, ax = plt.subplots()
draw_welfare_panel(ax, result, title="Uniform + Gaussian")
fig.savefig("one_panel.png")
```

### Full thesis figure

```python
from figure2 import default_panel_specs, plot_figure2

plot_figure2(default_panel_specs(tau=0.5, k=1.0), save_path="output1.png", use_tex=False)
```

---

## Citation

> Hsieh, P.-J. (2025). *Understanding 2.5-Degree Price Discrimination: Imperfect Signals, Pricing, and Welfare*. Master 1 Thesis, Toulouse School of Economics.

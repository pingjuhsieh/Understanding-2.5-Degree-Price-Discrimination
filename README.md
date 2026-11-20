# Screening with Imperfect Signals

Replication code for the numerical illustrations in *Screening with Imperfect Signals*.

```bash
git clone https://github.com/pingjuhsieh/screening-imperfect-signals.git
cd screening-imperfect-signals
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Requires Python 3.10 or later. Run the scripts from this directory. The three PNGs they write are the figures included in the paper.

| Script | Writes | Paper figure |
|---|---|---|
| `fig_precision.py` | `precision.png` | `fig:precision` — surplus against signal noise |
| `fig_phase.py` | `phase_diagram.png` | `fig:phase` — profit, consumer surplus, and welfare on \((\underline v,\tau)\) |
| `fig_decomposition.py` | `output1.png` | `fig:welfare_4panel` — expansion dividend and variance penalty |
| `decomposition_panel.py` | — | one panel of `output1.png`; imported by `fig_decomposition.py` |
| `screening_model/` | — | solver used by the three figure scripts |

The trapezoid in the text (`fig:welfare_trapezoid`) is TikZ, not a Python figure.

```bash
python3 fig_precision.py --figure-only
python3 fig_phase.py --from-cache    # replot; omit the flag to recompute the grid
python3 fig_decomposition.py
```

`phase_diagram.txt` is the cached phase grid. `precision_numbers.txt` and `regularity_check.txt` are numeric checks, not figures.

Two scripts are not in the paper:

| Script | What it is |
|---|---|
| `bhw_segmentation.py` | Bergemann–Heumann–Wang frontier. Writes `bhw_segmentation.png`. |
| `check_regularity.py` | Log-concavity of the plotted posteriors. Writes `regularity_check.txt`. |


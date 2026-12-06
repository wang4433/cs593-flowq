# Paper Draft: *Can we go beyond DSRL?*

IEEE conference (`IEEEtran`) draft for the CS 59300 course project.

## Files
- `main.tex`: Self-contained IEEEtran LaTeX source (inline bibliography, ready for Overleaf).
- `figures/fig_main_results.pdf`: Main success-rate and paired execution-speedup figure.
- `figures/fig_diagnostics.pdf`: Image Can ($\beta=3$) action sensitivity and candidate-source ablation figure.
- `generate_figures.py`: Reproduces `figures/*.pdf` directly from `final_results/tables/*.csv`.
- `preview.pdf`: Local compiled preview (upload `main.tex` and `figures/` to Overleaf to build with the official `IEEEtran.cls`).

## Regenerating Figures
```bash
python3 paper/generate_figures.py
```

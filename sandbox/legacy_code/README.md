# Legacy code (not needed to build the paper)

Everything that used to be in `code/` and is no longer used. The paper is built by the
notebooks in `code/notebooks/` (see `code/README.md`); nothing here is imported by them.

| Path | What it was |
|---|---|
| `build_paper.py`, `paper_build/`, `_build/` | previous script-based build: Inkscape-style composites of Figs. 1, 2, 5, 6, S1, staging and LaTeX |
| `fig3.py`, `fig3a.py`, `fig3_extension.py`, `fig3_sampling.py`, `main.py`, `main_theory.py`, `fig4_theory.py` | earlier theory-figure scripts (`fig4_theory.py` = script version of `fig4_mean_field_theory.ipynb`) |
| `code_Rich/` | the original notebooks and helpers (`nlsh.py`, `place_stats.py`), their figure panels in `figs/`, and the other dimensionality-sweep caches (the one used by Fig. 1 is in `code/notebooks/data/`) |
| `data_analsys/` | mean-field (Gaussian-process) version of Figs. 3, S2, S3: plotting scripts, `figs/`, the full `match_params.py` with the mean-field scan, `match_params_lastlayer.py` (scans of alternative last layers), and their results in `match_out/` |
| `notebooks/` | `fig3_parameter_scan.ipynb` (mean-field scan) and `fig3_last_layer_exploration.ipynb` (finite / sparse last layers vs whole simulated network), with their outputs; superseded by `code/notebooks/fig3_network_fit.ipynb` |

The scripts expect their old locations: the analysis modules they import are now in
`code/ca1_analysis/` (formerly `code/data_analsys/`), so paths need adjusting before running them.

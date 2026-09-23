# Reproducible paper build

One-command pipeline that regenerates manuscript figures, stages them into
`paper_overleaf_repo/Figures/`, and compiles both PDFs.

## Quick start

```bash
cd code
pip install -r requirements.txt
python build_paper.py
```

From the repo root:

```bash
python code/build_paper.py
```

Outputs:

- Staged figures: `paper_overleaf_repo/Figures/fig_{1-6,s1-s3}.pdf`
- Main PDF: `paper_overleaf_repo/main.pdf`
- Supplementary PDF: `paper_overleaf_repo/main_supplementary.pdf`
- Build artifacts / diffs: `code/_build/`

## What the build does

1. **Preflight** — checks raw `data/`, score caches, EVR caches, `pdflatex`/`bibtex`
2. **Notebooks** (`code_Rich/`) — skipped when component panels already exist; use `--force-notebooks` or `--from-scratch` to re-run
3. **Empirical figures** — `data_analsys/plot_match_figures.py` → manuscript **Fig. 3, S2, S3** (uses cached 7,200-configuration scores by default)
4. **Theory panels** — `fig3a.py`, `fig3_extension.py`, `main_theory.py` → `code/_build/theory/` then composed as manuscript **Fig. 4** (legacy scripts still use internal name `fig_3`)
5. **Composites** — programmatic layouts in `paper_build/layouts/` rebuild Figs **1, 2, 4, 5, 6, S1** without opening Inkscape; visual MAE vs `sandbox/archive/inkscape_figures/` decides whether to stage the composed PDF or the archived reference
6. **LaTeX** — `pdflatex` → `bibtex` → `pdflatex` ×2 for `main.tex` and `main_supplementary.tex`

## Modes

| Command | Purpose |
|---|---|
| `python build_paper.py` | Standard cache-aware build |
| `python build_paper.py --from-scratch` | Also recompute `evrs_*.npy` via notebook `1C` |
| `python build_paper.py --force-notebooks` | Re-run all `code_Rich` notebooks even if panels exist |
| `python build_paper.py --theory-full` | Theory without `--fast` |
| `python build_paper.py --rescan` | Reminder flag: refresh empirical grids via `match_params.py` first |
| `python build_paper.py --figures-only` | Skip LaTeX |
| `python build_paper.py --latex-only` | Compile only |
| `python build_paper.py --clean-generated` | Wipe `code/_build` first |
| `python build_paper.py --skip-notebooks --skip-theory` | Compose/stage from existing panels + empirical only |

## Required data & caches

**Preserved (do not delete):**

- `data/data_science/`, `data/data_nature/` — raw `.mat` datasets
- `code/data_analsys/match_out/*_scores.csv`, `targets_*.pkl` — validated 7,200-config match caches
- `code/code_Rich/evrs_*.npy` — dimensionality sweep caches for Fig. 1
- `sandbox/archive/inkscape_figures/` — immutable Inkscape visual references

**Environment overrides (minimal plumbing):**

- `PAPER_FIGS_DIR` — empirical figure output dir (default `data_analsys/figs`)
- `PAPER_BUILD_THEORY_DIR` — theory panel output dir (default `overleaf/`; build sets `_build/theory`)

## Figure naming (important)

| Manuscript | Generator | Legacy name to avoid |
|---|---|---|
| `fig_3` | empirical `paper_fig2im_data_vs_model` | old theory `fig_3` |
| `fig_4` | theory composite | scripts still emit `fig_3` into the build theory dir |
| `fig_s2` | `science_supplementary_conditions` | legacy `overleaf/fig_s2.pdf` (theory) |
| `fig_s3` | `nature_supplementary_conditions` | legacy `overleaf/fig_s3.pdf` (theory) |

## Layouts & provenance

- `paper_build/provenance.json` — active figure provenance
- `paper_build/layouts/*.json` — canvas size, panel boxes, letters, file map
- `paper_build/schematics/` — static schematic artwork extracted from notebooks/Inkscape sources
- `code/_build/diffs/` — image-difference reports vs archived Inkscape PDFs

## Failures

The build stops with a concise message on missing datasets/caches, notebook errors (when forced), missing panel assets, empty staged figures, LaTeX errors, undefined citations, or unresolved references.

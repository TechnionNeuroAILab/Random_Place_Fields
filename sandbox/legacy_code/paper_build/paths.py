"""Canonical paths for the reproducible paper build."""
from __future__ import annotations

import os
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = CODE_DIR.parent
BUILD_DIR = Path(os.environ.get("PAPER_BUILD_DIR", str(CODE_DIR / "_build")))
MANUSCRIPT_DIR = PROJECT_ROOT / "paper_overleaf_repo"
MANUSCRIPT_FIGURES = MANUSCRIPT_DIR / "Figures"
ARCHIVE_INKSCAPE = PROJECT_ROOT / "sandbox" / "archive" / "inkscape_figures"
CODE_RICH = CODE_DIR / "code_Rich"
CODE_RICH_FIGS = CODE_RICH / "figs"
DATA_ANALYSIS = CODE_DIR / "data_analsys"
MATCH_OUT = DATA_ANALYSIS / "match_out"
DATA_ANALYSIS_FIGS = DATA_ANALYSIS / "figs"
PAPER_BUILD = CODE_DIR / "paper_build"
LAYOUTS = PAPER_BUILD / "layouts"
SCHEMATICS = PAPER_BUILD / "schematics"
COMPOSITES = BUILD_DIR / "composites"
DIFFS = BUILD_DIR / "diffs"
THEORY_OUT = BUILD_DIR / "theory"
NOTEBOOK_LOG = BUILD_DIR / "notebook_logs"


def ensure_build_dirs() -> None:
    for path in (BUILD_DIR, COMPOSITES, DIFFS, THEORY_OUT, NOTEBOOK_LOG, DATA_ANALYSIS_FIGS):
        path.mkdir(parents=True, exist_ok=True)

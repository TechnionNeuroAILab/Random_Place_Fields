"""Figure manifest: manuscript names → generators, layouts, staging."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .paths import (
    ARCHIVE_INKSCAPE,
    CODE_RICH,
    CODE_RICH_FIGS,
    DATA_ANALYSIS_FIGS,
    LAYOUTS,
    SCHEMATICS,
    THEORY_OUT,
)


@dataclass(frozen=True)
class FigureSpec:
    name: str
    kind: str  # "composite" | "direct" | "theory_composite"
    panel_letters: tuple[str, ...]
    layout: Path | None = None
    source_stem: str | None = None  # under DATA_ANALYSIS_FIGS for direct
    notebook_keys: tuple[str, ...] = ()
    scripts: tuple[str, ...] = ()
    archive_pdf: Path | None = None
    component_globs: tuple[str, ...] = ()
    notes: str = ""


FIGURES: dict[str, FigureSpec] = {
    "fig_1": FigureSpec(
        name="fig_1",
        kind="composite",
        panel_letters=tuple("abcdefghi"),
        layout=LAYOUTS / "fig_1.json",
        notebook_keys=("1A", "1B", "1D"),
        archive_pdf=ARCHIVE_INKSCAPE / "fig_1.pdf",
        component_globs=(
            "1_schematic.svg",
            "1_lsh_D5.svg",
            "1_aucs.svg",
            "1_evr_nlsh.svg",
            "1_dims_v_N.svg",
            "1_dim_vs_d.svg",
        ),
        notes="1C optional (evrs caches); schematic is static art.",
    ),
    "fig_2": FigureSpec(
        name="fig_2",
        kind="composite",
        panel_letters=tuple("abcdefghijklm"),
        layout=LAYOUTS / "fig_2.json",
        notebook_keys=("2A", "2B"),
        archive_pdf=ARCHIVE_INKSCAPE / "fig_2.pdf",
        component_globs=(
            "2_envs.svg",
            "2_place_fields_L1.svg",
            "2_place_fields_L3.svg",
            "2_place_fields_L5.svg",
            "2_place_fields_L10.svg",
            "2_layer_inputs.svg",
            "2_place_field_hists.svg",
        ),
    ),
    "fig_3": FigureSpec(
        name="fig_3",
        kind="direct",
        panel_letters=tuple("abcd"),
        source_stem="paper_fig2im_data_vs_model",
        scripts=("data_analsys/plot_match_figures.py",),
        notes="Empirical CA1 match; uses match_out score caches by default.",
    ),
    "fig_4": FigureSpec(
        name="fig_4",
        kind="theory_composite",
        panel_letters=tuple("abcdef"),
        layout=LAYOUTS / "fig_4.json",
        scripts=("fig3a.py", "fig3_extension.py", "main_theory.py"),
        archive_pdf=ARCHIVE_INKSCAPE / "fig_4.pdf",
        notes="Theory scripts emit legacy fig_3 / fig3a_panel / fig3_extension; composed as fig_4.",
    ),
    "fig_5": FigureSpec(
        name="fig_5",
        kind="composite",
        panel_letters=tuple("ab"),
        layout=LAYOUTS / "fig_5.json",
        notebook_keys=("4B",),
        archive_pdf=ARCHIVE_INKSCAPE / "fig_5.pdf",
        component_globs=(
            "4_place_fields_2d/main/4_place_fields_N2000_Q0.1_G5_B5_D1_env_1.svg",
            "4_place_fields_2d/main/4_place_fields_N2000_Q0.1_G5_B5_D5_env_1.svg",
            "4_place_fields_2d/main/4_place_fields_N2000_Q0.1_G5_B5_D7_env_1.svg",
            "4_place_fields_2d/main/4_place_fields_N2000_Q0.1_G5_B5_D9_env_1.svg",
            "4_place_fields_2d/main/4_place_fields_N2000_Q0.1_G10000.0_B5_D2_env_1.svg",
            "4_place_fields_2d/main/4_place_fields_N2000_Q0.1_G10000.0_B5_D3_env_1.svg",
            "4_place_fields_2d/main/4_place_fields_N2000_Q0.1_G5_B1_D8_env_1.svg",
            "4_place_fields_2d/main/4_place_fields_N2000_Q0.1_G15_B0.1_D6_env_1.svg",
        ),
    ),
    "fig_6": FigureSpec(
        name="fig_6",
        kind="composite",
        panel_letters=tuple("abcdef"),
        layout=LAYOUTS / "fig_6.json",
        notebook_keys=("5A",),
        archive_pdf=ARCHIVE_INKSCAPE / "fig_6.pdf",
        component_globs=(
            "5_generalization_inputs.svg",
            "5_interpolation.svg",
            "5_extrapolation.svg",
            "5_labeling.svg",
            "5_flexibility.svg",
        ),
    ),
    "fig_s1": FigureSpec(
        name="fig_s1",
        kind="composite",
        panel_letters=tuple("a"),
        layout=LAYOUTS / "fig_s1.json",
        notebook_keys=("4B",),
        archive_pdf=ARCHIVE_INKSCAPE / "fig_s1.pdf",
        component_globs=("4_place_fields_2d/main/*.svg",),
    ),
    "fig_s2": FigureSpec(
        name="fig_s2",
        kind="direct",
        panel_letters=tuple("a"),
        source_stem="science_supplementary_conditions",
        scripts=("data_analsys/plot_match_figures.py",),
        notes="Empirical Rich2014 supp; not legacy theory overleaf/fig_s2.pdf.",
    ),
    "fig_s3": FigureSpec(
        name="fig_s3",
        kind="direct",
        panel_letters=tuple("a"),
        source_stem="nature_supplementary_conditions",
        scripts=("data_analsys/plot_match_figures.py",),
        notes="Empirical bats supp; not legacy theory overleaf/fig_s3.pdf.",
    ),
}

MANUSCRIPT_ORDER = (
    "fig_1",
    "fig_2",
    "fig_3",
    "fig_4",
    "fig_5",
    "fig_6",
    "fig_s1",
    "fig_s2",
    "fig_s3",
)

# Notebook execution order (dependency-aware). 1C skipped unless from_scratch.
NOTEBOOK_PIPELINE = (
    ("1A", "1A_rmlp_demo.ipynb"),
    ("1B", "1B_input_separation.ipynb"),
    ("1C", "1C_rmlp_scaling_save.ipynb"),  # expensive; opt-in
    ("1D", "1D_rmlp_scaling_view.ipynb"),
    ("2B", "2B_input_schematic.ipynb"),
    ("2A", "2A_place_fields_1d.ipynb"),
    ("4B", "4B_open_field_multi_env.ipynb"),
    ("5A", "5A_learning.ipynb"),
)


def resolve_component(rel: str) -> Path:
    """Resolve a component path relative to code_Rich/figs or schematics."""
    if rel.startswith("schematics/"):
        return SCHEMATICS / rel.split("/", 1)[1]
    return CODE_RICH_FIGS / rel


def theory_panel_paths() -> dict[str, Path]:
    return {
        "fig3a": THEORY_OUT / "fig3a_panel.pdf",
        "extension": THEORY_OUT / "fig3_extension.pdf",
        "main": THEORY_OUT / "fig_3.pdf",
    }


def direct_source_pdf(stem: str) -> Path:
    return DATA_ANALYSIS_FIGS / f"{stem}.pdf"

#!/usr/bin/env python3
"""One-command reproducible paper build.

Stages manuscript figures into paper_overleaf_repo/Figures and compiles
main.tex + main_supplementary.tex.

Usage (from repo root or code/):
    python code/build_paper.py
    python code/build_paper.py --from-scratch
    python code/build_paper.py --skip-notebooks --skip-theory
    python code/build_paper.py --figures-only
    python code/build_paper.py --latex-only
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from paper_build.compositor import (  # noqa: E402
    BuildError,
    compose_layout,
    copy_reference_pdf,
    load_layout,
)
from paper_build.manifest import (  # noqa: E402
    FIGURES,
    MANUSCRIPT_ORDER,
    direct_source_pdf,
    theory_panel_paths,
)
from paper_build.notebooks import run_code_rich_notebooks  # noqa: E402
from paper_build.paths import (  # noqa: E402
    ARCHIVE_INKSCAPE,
    BUILD_DIR,
    CODE_DIR as _CODE,
    CODE_RICH,
    CODE_RICH_FIGS,
    COMPOSITES,
    DATA_ANALYSIS,
    MANUSCRIPT_DIR,
    MANUSCRIPT_FIGURES,
    MATCH_OUT,
    PROJECT_ROOT,
    SCHEMATICS,
    THEORY_OUT,
    ensure_build_dirs,
)
from paper_build.visual_compare import compare_pdfs  # noqa: E402


def _die(msg: str, code: int = 1) -> None:
    print(f"ERROR: {msg}", file=sys.stderr)
    raise SystemExit(code)


def _resolve_mapped_path(rel: str) -> Path:
    """Resolve layout file_map entries relative to project / code roots."""
    rel = rel.replace("\\", "/")
    if rel.startswith("schematics/"):
        return SCHEMATICS / rel.split("/", 1)[1]
    if rel.startswith("code_Rich/"):
        return _CODE / rel
    if rel.startswith("_build/"):
        return _CODE / rel
    if rel.startswith("data_analsys/"):
        return _CODE / rel
    p = PROJECT_ROOT / rel
    if p.exists():
        return p
    return _CODE / rel


def preflight(require_data: bool = True, require_caches: bool = True) -> list[str]:
    notes: list[str] = []
    ensure_build_dirs()
    if not MANUSCRIPT_DIR.is_dir():
        _die(f"Missing manuscript tree: {MANUSCRIPT_DIR}")
    MANUSCRIPT_FIGURES.mkdir(parents=True, exist_ok=True)

    data_root = PROJECT_ROOT / "data"
    if require_data:
        for sub in ("data_science", "data_nature"):
            if not (data_root / sub).is_dir():
                _die(f"Missing raw dataset folder: data/{sub}")
        notes.append("raw datasets present under data/")

    if require_caches:
        for name in (
            "rich2014_scores.csv",
            "ca1_bats_scores.csv",
            "targets_rich2014.pkl",
            "targets_ca1_bats.pkl",
        ):
            path = MATCH_OUT / name
            if not path.is_file():
                _die(
                    f"Missing score/target cache {path}. "
                    "Run match_params.py or pass --rescan (expensive)."
                )
        notes.append("using validated match_out score caches (7200-config search)")
        evrs = list(CODE_RICH.glob("evrs_*.npy"))
        if evrs:
            notes.append(f"using {len(evrs)} code_Rich evrs_*.npy dimensionality caches")
        else:
            notes.append("WARNING: no evrs_*.npy caches; Fig.1 scaling needs --from-scratch")

    for cmd in ("pdflatex", "bibtex"):
        if shutil.which(cmd) is None:
            _die(f"Required executable not on PATH: {cmd}")
    return notes


def run_empirical(rescan: bool = False) -> None:
    """Regenerate Fig. 3 / S2 / S3 via plot_match_figures.py (cache-aware)."""
    env = os.environ.copy()
    env["PAPER_FIGS_DIR"] = str(DATA_ANALYSIS / "figs")
    (DATA_ANALYSIS / "figs").mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(DATA_ANALYSIS / "plot_match_figures.py"), "--dataset", "both"]
    if rescan:
        print("  [empirical] NOTE: --rescan does not re-run the 7200-config grid here;")
        print("               re-run match_params.py separately for a full rescan.")
    print("  [empirical] plot_match_figures.py")
    proc = subprocess.run(cmd, cwd=str(DATA_ANALYSIS), env=env)
    if proc.returncode != 0:
        _die("plot_match_figures.py failed")


def run_theory(fast: bool = True) -> None:
    """Regenerate theory panels into _build/theory (manuscript Fig. 4 components)."""
    THEORY_OUT.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PAPER_BUILD_THEORY_DIR"] = str(THEORY_OUT)

    # Prefer existing validated panels if present under legacy overleaf/ and fast skip.
    for script in ("fig3a.py", "fig3_extension.py"):
        print(f"  [theory] {script}")
        proc = subprocess.run([sys.executable, str(_CODE / script)], cwd=str(_CODE), env=env)
        if proc.returncode != 0:
            _die(f"{script} failed")

    cmd = [sys.executable, str(_CODE / "main_theory.py"), "--target", "main"]
    if fast:
        cmd.append("--fast")
    print("  [theory] main_theory.py --target main" + (" --fast" if fast else ""))
    proc = subprocess.run(cmd, cwd=str(_CODE), env=env)
    if proc.returncode != 0:
        _die("main_theory.py failed")

    # Report naming collision avoidance.
    print("  [theory] panels written under", THEORY_OUT)
    print("  [theory] manuscript name is fig_4 (not legacy fig_3 / overleaf/fig_s2)")


def _panel_files_from_layout(layout: dict) -> dict[str, Path]:
    mapping = layout.get("file_map", {})
    out: dict[str, Path] = {}
    missing = []
    for key, rel in mapping.items():
        path = _resolve_mapped_path(rel)
        if not path.is_file():
            missing.append(f"{key} -> {path}")
        else:
            out[key] = path
    if missing:
        raise BuildError("Missing panel assets:\n  " + "\n  ".join(missing))
    return out


def compose_and_stage_composites(mae_threshold: float = 18.0) -> dict[str, dict]:
    """Compose Inkscape-replacement figures; stage composed or archive fallback."""
    reports: dict[str, dict] = {}
    for name in MANUSCRIPT_ORDER:
        spec = FIGURES[name]
        if spec.kind not in ("composite", "theory_composite"):
            continue
        print(f"  [compose] {name}")
        layout = load_layout(spec.layout)
        dest = MANUSCRIPT_FIGURES / f"{name}.pdf"
        composed_stem = COMPOSITES / name
        staged_via = "composed"
        try:
            panels = _panel_files_from_layout(layout)
            result = compose_layout(layout, panels, composed_stem)
            composed_pdf = Path(result["pdf"])
            # Structural letter check
            expected = {p.get("letter") for p in layout.get("panels", []) if p.get("letter")}
            got = set(result.get("letters") or [])
            if expected and expected != got:
                print(f"    WARNING: panel letters expected={sorted(expected)} got={sorted(got)}")
            if spec.archive_pdf and spec.archive_pdf.is_file():
                cmp = compare_pdfs(composed_pdf, spec.archive_pdf, name)
                reports[name] = cmp
                if cmp["mae"] > mae_threshold:
                    print(
                        f"    visual MAE={cmp['mae']:.2f} > {mae_threshold}; "
                        f"staging archived Inkscape reference for manuscript fidelity"
                    )
                    copy_reference_pdf(spec.archive_pdf, dest)
                    staged_via = "archive_fallback"
                else:
                    shutil.copy2(composed_pdf, dest)
                    png = composed_stem.with_suffix(".png")
                    if png.is_file():
                        shutil.copy2(png, dest.with_suffix(".png"))
            else:
                shutil.copy2(composed_pdf, dest)
            reports.setdefault(name, {})["staged_via"] = staged_via
            reports[name]["composed"] = str(composed_pdf)
        except BuildError as exc:
            print(f"    compose failed: {exc}")
            if spec.archive_pdf and spec.archive_pdf.is_file():
                print("    staging archived reference")
                copy_reference_pdf(spec.archive_pdf, dest)
                reports[name] = {"staged_via": "archive_only", "error": str(exc)}
            else:
                _die(f"Cannot stage {name}: {exc}")
        # Nonempty check
        if not dest.is_file() or dest.stat().st_size < 1000:
            _die(f"Staged figure missing or too small: {dest}")
    return reports


def stage_direct_figures() -> None:
    mapping = {
        "fig_3": "paper_fig2im_data_vs_model",
        "fig_s2": "science_supplementary_conditions",
        "fig_s3": "nature_supplementary_conditions",
    }
    for name, stem in mapping.items():
        src = direct_source_pdf(stem)
        if not src.is_file():
            _die(f"Missing regenerated figure {src}")
        dest = MANUSCRIPT_FIGURES / f"{name}.pdf"
        shutil.copy2(src, dest)
        png = src.with_suffix(".png")
        if png.is_file():
            shutil.copy2(png, dest.with_suffix(".png"))
        if dest.stat().st_size < 1000:
            _die(f"Staged figure too small: {dest}")
        print(f"  [stage] {src.name} -> {name}.pdf")
        # Collision warning
        legacy = PROJECT_ROOT / "sandbox" / "legacy_overleaf" / f"{name}.pdf"
        if not legacy.is_file():
            legacy = PROJECT_ROOT / "overleaf" / f"{name}.pdf"
        if legacy.is_file() and name in ("fig_s2", "fig_s3"):
            print(
                f"    NOTE: ignoring legacy {legacy} "
                "(theory leftover; manuscript uses empirical match figure)"
            )


def structural_checks() -> None:
    for name in MANUSCRIPT_ORDER:
        pdf = MANUSCRIPT_FIGURES / f"{name}.pdf"
        if not pdf.is_file():
            _die(f"Missing staged figure: {pdf}")
        if pdf.stat().st_size < 1000:
            _die(f"Empty/tiny staged figure: {pdf}")
    print("  [check] all 9 manuscript figure PDFs present and nonempty")


def compile_latex(doc: str) -> None:
    """pdflatex → bibtex → pdflatex → pdflatex for a manuscript .tex stem."""
    tex = MANUSCRIPT_DIR / f"{doc}.tex"
    if not tex.is_file():
        _die(f"Missing {tex}")
    cwd = str(MANUSCRIPT_DIR)

    def run(cmd: list[str]) -> None:
        print("   ", " ".join(cmd))
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        log = BUILD_DIR / f"{doc}_{cmd[0]}.log"
        log.write_text(proc.stdout or "", encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            # show tail
            tail = (proc.stdout or "")[-2000:]
            print(tail)
            _die(f"{cmd[0]} failed for {doc}.tex (see {log})")

    run(["pdflatex", "-interaction=nonstopmode", f"{doc}.tex"])
    run(["bibtex", doc])
    run(["pdflatex", "-interaction=nonstopmode", f"{doc}.tex"])
    run(["pdflatex", "-interaction=nonstopmode", f"{doc}.tex"])

    # Scan log for unresolved references / missing graphics
    main_log = MANUSCRIPT_DIR / f"{doc}.log"
    text = main_log.read_text(encoding="utf-8", errors="replace") if main_log.is_file() else ""
    problems = []
    for needle, label in (
        ("LaTeX Warning: Reference `", "unresolved reference"),
        ("LaTeX Warning: Citation `", "undefined citation"),
        ("File `", None),  # handled below
    ):
        if needle.startswith("File `"):
            continue
        if needle in text:
            problems.append(label)
    if "Error: File `" in text or "not found" in text.lower() and "figure" in text.lower():
        # more precise missing graphics
        for line in text.splitlines():
            if "Error: File `" in line or ("not found" in line and ".pdf" in line):
                problems.append(line.strip())
    pdf = MANUSCRIPT_DIR / f"{doc}.pdf"
    if not pdf.is_file() or pdf.stat().st_size < 10_000:
        _die(f"Expected PDF not produced: {pdf}")
    if problems:
        _die(f"LaTeX issues in {doc}: " + "; ".join(problems[:8]))
    print(f"  [latex] OK {pdf} ({pdf.stat().st_size} bytes)")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--from-scratch", action="store_true", help="Recompute expensive EVR caches (1C)")
    p.add_argument("--rescan", action="store_true", help="Flag that empirical caches should be refreshed externally")
    p.add_argument("--skip-notebooks", action="store_true", help="Do not execute code_Rich notebooks")
    p.add_argument(
        "--force-notebooks",
        action="store_true",
        help="Run notebooks even when component panels already exist",
    )
    p.add_argument("--skip-theory", action="store_true", help="Skip theory panel regeneration")
    p.add_argument("--skip-empirical", action="store_true", help="Skip empirical match figure regeneration")
    p.add_argument("--figures-only", action="store_true", help="Skip LaTeX compilation")
    p.add_argument("--latex-only", action="store_true", help="Only compile LaTeX (assume figures staged)")
    p.add_argument("--theory-full", action="store_true", help="Run theory without --fast")
    p.add_argument("--mae-threshold", type=float, default=12.0)
    p.add_argument("--clean-generated", action="store_true", help="Wipe code/_build before running")
    return p.parse_args()


def _rich_components_ready() -> bool:
    """True when cached notebook panel outputs needed for composites already exist."""
    required = [
        CODE_RICH_FIGS / "1_aucs.svg",
        CODE_RICH_FIGS / "1_evr_nlsh.svg",
        CODE_RICH_FIGS / "1_dims_v_N.svg",
        CODE_RICH_FIGS / "1_dim_vs_d.svg",
        CODE_RICH_FIGS / "1_lsh_D5.svg",
        CODE_RICH_FIGS / "2_envs.svg",
        CODE_RICH_FIGS / "2_place_fields_L1.svg",
        CODE_RICH_FIGS / "2_place_field_hists.svg",
        CODE_RICH_FIGS / "5_generalization_inputs.svg",
        CODE_RICH_FIGS / "5_flexibility.svg",
        CODE_RICH_FIGS / "4_place_fields_2d" / "main" / "4_place_fields_N2000_Q0.1_G5_B5_D1_env_1.svg",
    ]
    missing = [p for p in required if not p.is_file()]
    if missing:
        print("  [notebooks] missing components:")
        for p in missing[:8]:
            print("   ", p)
        return False
    return True


def main() -> None:
    args = parse_args()
    os.chdir(PROJECT_ROOT)
    ensure_build_dirs()

    if args.clean_generated and BUILD_DIR.exists():
        shutil.rmtree(BUILD_DIR)
        ensure_build_dirs()
        print("[clean] removed", BUILD_DIR)

    if args.latex_only:
        structural_checks()
        compile_latex("main")
        compile_latex("main_supplementary")
        print("DONE (latex-only)")
        return

    notes = preflight(require_data=not args.skip_empirical, require_caches=not args.skip_empirical)
    for n in notes:
        print("[preflight]", n)

    if not args.skip_notebooks:
        print("[stage] notebooks")
        if not args.force_notebooks and not args.from_scratch and _rich_components_ready():
            print("  [skip] component panels present (pass --force-notebooks to re-run)")
        else:
            try:
                run_code_rich_notebooks(
                    keys=None,
                    from_scratch=args.from_scratch,
                    skip_expensive=True,
                )
            except BuildError as exc:
                print(f"  WARNING: notebook stage issue: {exc}")
                print("  continuing with existing component panels / archives")

    if not args.skip_empirical:
        print("[stage] empirical figures (Fig. 3, S2, S3)")
        run_empirical(rescan=args.rescan)
        stage_direct_figures()

    if not args.skip_theory:
        print("[stage] theory panels (Fig. 4 components)")
        # If theory is slow, allow using previously built panels or seed from overleaf
        try:
            run_theory(fast=not args.theory_full)
        except SystemExit:
            raise
        except Exception as exc:
            print(f"  WARNING: theory generation failed ({exc}); trying legacy overleaf copies")
            THEORY_OUT.mkdir(parents=True, exist_ok=True)
            for src_name, dst_name in (
                ("fig3a_panel.pdf", "fig3a_panel.pdf"),
                ("fig3_extension.pdf", "fig3_extension.pdf"),
                ("fig_3.pdf", "fig_3.pdf"),
            ):
                src = PROJECT_ROOT / "sandbox" / "legacy_overleaf" / src_name
                if not src.is_file():
                    src = PROJECT_ROOT / "overleaf" / src_name
                if src.is_file():
                    shutil.copy2(src, THEORY_OUT / dst_name)
                    print(f"    seeded {dst_name} from {src.parent.name}/")

    print("[stage] compose composites (Figs 1,2,4,5,6,S1)")
    reports = compose_and_stage_composites(mae_threshold=args.mae_threshold)
    (BUILD_DIR / "visual_reports.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")

    structural_checks()

    if not args.figures_only:
        print("[stage] LaTeX")
        compile_latex("main")
        compile_latex("main_supplementary")

    print("DONE")
    print("  figures:", MANUSCRIPT_FIGURES)
    print("  build artifacts:", BUILD_DIR)
    for name, rep in reports.items():
        via = rep.get("staged_via", "?")
        mae = rep.get("mae")
        extra = f" MAE={mae:.2f}" if isinstance(mae, float) else ""
        print(f"  {name}: staged via {via}{extra}")


if __name__ == "__main__":
    main()

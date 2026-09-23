"""Noninteractive notebook execution with deterministic seeds."""
from __future__ import annotations

import os
from pathlib import Path

from .compositor import BuildError
from .manifest import NOTEBOOK_PIPELINE
from .paths import CODE_RICH, NOTEBOOK_LOG, ensure_build_dirs


def _inject_seed_and_outdir(nb, seed: int = 0) -> None:
    """Prepend a cell that sets seeds; does not rewrite notebook on disk."""
    import nbformat

    preamble = (
        "import os, random\n"
        "os.environ.setdefault('PYTHONHASHSEED', '0')\n"
        f"SEED = {seed}\n"
        "try:\n"
        "    import numpy as np\n"
        "    np.random.seed(SEED)\n"
        "except Exception:\n"
        "    pass\n"
        "random.seed(SEED)\n"
        "try:\n"
        "    import torch\n"
        "    torch.manual_seed(SEED)\n"
        "except Exception:\n"
        "    pass\n"
    )
    cell = nbformat.v4.new_code_cell(preamble)
    nb.cells.insert(0, cell)


def run_notebook(path: Path, timeout: int = 7200, seed: int = 0) -> Path:
    import nbformat
    from nbclient import NotebookClient

    ensure_build_dirs()
    if not path.is_file():
        raise BuildError(f"Notebook not found: {path}")
    log = NOTEBOOK_LOG / f"{path.stem}.log"
    nb = nbformat.read(str(path), as_version=4)
    _inject_seed_and_outdir(nb, seed=seed)
    client = NotebookClient(
        nb,
        timeout=timeout,
        kernel_name="python3",
        resources={"metadata": {"path": str(path.parent)}},
    )
    try:
        client.execute()
        log.write_text(f"OK: {path.name}\n", encoding="utf-8")
    except Exception as exc:
        log.write_text(f"FAIL: {path.name}\n{exc}\n", encoding="utf-8")
        raise BuildError(f"Notebook failed: {path.name}: {exc}") from exc
    return log


def run_code_rich_notebooks(
    keys: list[str] | None = None,
    from_scratch: bool = False,
    skip_expensive: bool = True,
) -> list[str]:
    """Execute code_Rich notebooks in dependency order.

    By default skips 1C (EVR sweep) when caches exist unless from_scratch.
    """
    ensure_build_dirs()
    ran: list[str] = []
    wanted = set(keys) if keys else None
    evrs = list(CODE_RICH.glob("evrs_*.npy"))

    os.chdir(CODE_RICH)
    for key, fname in NOTEBOOK_PIPELINE:
        if wanted is not None and key not in wanted:
            continue
        if key == "1C" and skip_expensive and not from_scratch and evrs:
            print(f"  [skip] {fname} (using {len(evrs)} evrs_*.npy caches)")
            continue
        if key == "1C" and from_scratch:
            print(f"  [from-scratch] {fname}")
        print(f"  [notebook] {fname}")
        run_notebook(CODE_RICH / fname)
        ran.append(key)
    return ran

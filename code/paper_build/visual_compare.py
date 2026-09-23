"""Visual regression vs archived Inkscape references."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import fitz
import numpy as np
from PIL import Image

from .compositor import BuildError
from .paths import DIFFS, ensure_build_dirs


def _raster(pdf: Path, max_side: int = 1200) -> Image.Image:
    doc = fitz.open(pdf)
    try:
        page = doc[0]
        zoom = 2.0
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
        im = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    finally:
        doc.close()
    w, h = im.size
    scale = min(1.0, max_side / max(w, h))
    if scale < 1.0:
        im = im.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
    return im


def compare_pdfs(
    candidate: Path,
    reference: Path,
    name: str,
    mae_warn: float = 25.0,
) -> dict[str, Any]:
    ensure_build_dirs()
    if not candidate.is_file():
        raise BuildError(f"Missing candidate PDF for compare: {candidate}")
    if not reference.is_file():
        raise BuildError(f"Missing reference PDF for compare: {reference}")

    a = _raster(candidate)
    b = _raster(reference)
    # Match dimensions
    w = min(a.width, b.width)
    h = min(a.height, b.height)
    a = a.crop((0, 0, w, h))
    b = b.crop((0, 0, w, h))
    aa = np.asarray(a, dtype=np.float32)
    bb = np.asarray(b, dtype=np.float32)
    diff = np.abs(aa - bb)
    mae = float(diff.mean())
    # Amplify for visibility
    heat = np.clip(diff.mean(axis=2) * 3.0, 0, 255).astype(np.uint8)
    heat_rgb = np.stack([heat, np.zeros_like(heat), heat], axis=2)
    out_png = DIFFS / f"{name}_diff.png"
    Image.fromarray(heat_rgb).save(out_png)
    report = {
        "name": name,
        "candidate": str(candidate),
        "reference": str(reference),
        "mae": mae,
        "warn": mae > mae_warn,
        "diff_png": str(out_png),
        "size": [w, h],
    }
    (DIFFS / f"{name}_diff.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report

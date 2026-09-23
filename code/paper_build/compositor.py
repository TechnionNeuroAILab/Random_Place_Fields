"""SVG/PDF compositor: place panel assets onto a canvas and export."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF
from PIL import Image, ImageDraw, ImageFont

from .paths import COMPOSITES, ensure_build_dirs


class BuildError(RuntimeError):
    pass


def load_layout(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise BuildError(f"Missing layout manifest: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _svg_to_pdf(svg_path: Path, pdf_path: Path) -> None:
    import contextlib
    import io

    from svglib.svglib import svg2rlg
    from reportlab.graphics import renderPDF

    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    # svglib prints Inkscape 90dpi notices to stderr; keep build logs clean.
    buf = io.StringIO()
    with contextlib.redirect_stderr(buf):
        drawing = svg2rlg(str(svg_path))
    if drawing is None:
        raise BuildError(f"svglib failed to parse {svg_path}")
    renderPDF.drawToFile(drawing, str(pdf_path))


def _rasterize_pdf(pdf_path: Path, dpi: float = 150) -> Image.Image:
    doc = fitz.open(pdf_path)
    try:
        page = doc[0]
        zoom = dpi / 72.0
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
        return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    finally:
        doc.close()


def _panel_to_image(path: Path, dpi: float = 150) -> Image.Image:
    path = Path(path)
    if not path.is_file():
        raise BuildError(f"Missing panel asset: {path}")
    if path.suffix.lower() == ".png":
        return Image.open(path).convert("RGB")
    if path.suffix.lower() == ".pdf":
        return _rasterize_pdf(path, dpi=dpi)
    if path.suffix.lower() == ".svg":
        ensure_build_dirs()
        tmp = COMPOSITES / f"_tmp_{path.stem}_{os.getpid()}.pdf"
        try:
            _svg_to_pdf(path, tmp)
            return _rasterize_pdf(tmp, dpi=dpi)
        finally:
            try:
                if tmp.exists():
                    tmp.unlink()
            except OSError:
                pass
    raise BuildError(f"Unsupported panel type: {path}")


def _fit_image(im: Image.Image, box_w: int, box_h: int) -> Image.Image:
    if im.width == 0 or im.height == 0:
        return im
    scale = min(box_w / im.width, box_h / im.height)
    nw = max(1, int(im.width * scale))
    nh = max(1, int(im.height * scale))
    return im.resize((nw, nh), Image.Resampling.LANCZOS)


def _font(size: int):
    for name in (
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ):
        p = Path(name)
        if p.is_file():
            try:
                return ImageFont.truetype(str(p), size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def compose_layout(
    layout: dict[str, Any],
    panel_files: dict[str, Path],
    out_stem: Path,
    dpi: float = 150,
) -> dict[str, Path]:
    """Compose panels onto a white canvas; write PDF/PNG/SVG stubs.

    layout keys:
      canvas: {width, height} in points (1/72 in)
      panels: [{id, file_key, x, y, w, h, letter?, letter_x?, letter_y?}]
      background: optional hex color
    """
    ensure_build_dirs()
    cw = float(layout["canvas"]["width"])
    ch = float(layout["canvas"]["height"])
    scale = dpi / 72.0
    W, H = int(round(cw * scale)), int(round(ch * scale))
    bg = layout.get("background", "#FFFFFF")
    canvas = Image.new("RGB", (W, H), bg)
    draw = ImageDraw.Draw(canvas)
    font = _font(int(14 * scale))
    letters_seen: list[str] = []

    for panel in layout.get("panels", []):
        key = panel["file_key"]
        if key not in panel_files:
            raise BuildError(f"Layout references missing file_key '{key}'")
        src = panel_files[key]
        im = _panel_to_image(src, dpi=dpi)
        bx = int(round(panel["x"] * scale))
        by = int(round(panel["y"] * scale))
        bw = int(round(panel["w"] * scale))
        bh = int(round(panel["h"] * scale))
        fitted = _fit_image(im, bw, bh)
        # center inside box
        ox = bx + (bw - fitted.width) // 2
        oy = by + (bh - fitted.height) // 2
        canvas.paste(fitted, (ox, oy))
        letter = panel.get("letter")
        if letter:
            letters_seen.append(str(letter))
            lx = int(round(panel.get("letter_x", panel["x"] - 12) * scale))
            ly = int(round(panel.get("letter_y", panel["y"] + 12) * scale))
            draw.text((lx, ly), str(letter), fill="#000000", font=font)

    out_stem = Path(out_stem)
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    png_path = out_stem.with_suffix(".png")
    pdf_path = out_stem.with_suffix(".pdf")
    svg_path = out_stem.with_suffix(".svg")
    canvas.save(png_path)

    # Embed PNG into a single-page PDF via PyMuPDF for reliable sizing.
    doc = fitz.open()
    page = doc.new_page(width=cw, height=ch)
    page.insert_image(page.rect, filename=str(png_path))
    doc.save(str(pdf_path))
    doc.close()

    # Lightweight SVG wrapper referencing the PNG (for inspection).
    svg_path.write_text(
        f'<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'xmlns:xlink="http://www.w3.org/1999/xlink" '
        f'width="{cw}" height="{ch}" viewBox="0 0 {cw} {ch}">\n'
        f'  <image xlink:href="{png_path.name}" x="0" y="0" '
        f'width="{cw}" height="{ch}"/>\n'
        f"</svg>\n",
        encoding="utf-8",
    )

    return {"pdf": pdf_path, "png": png_path, "svg": svg_path, "letters": letters_seen}  # type: ignore[dict-item]


def export_reference_svg_to_pdf(svg_path: Path, pdf_path: Path) -> Path:
    """Programmatic Inkscape-free export of an archived composite SVG."""
    _svg_to_pdf(svg_path, pdf_path)
    return pdf_path


def copy_reference_pdf(archive_pdf: Path, dest_pdf: Path) -> Path:
    if not archive_pdf.is_file():
        raise BuildError(f"Missing archive PDF: {archive_pdf}")
    dest_pdf.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(archive_pdf, dest_pdf)
    svg_src = archive_pdf.with_suffix(".svg")
    if svg_src.is_file():
        shutil.copy2(svg_src, dest_pdf.with_suffix(".svg"))
    return dest_pdf


def write_svg_layout_preview(layout: dict[str, Any], panel_files: dict[str, Path], out_svg: Path) -> Path:
    """Write an SVG that embeds panel PDFs/SVGs as images via relative paths (structure only)."""
    cw = layout["canvas"]["width"]
    ch = layout["canvas"]["height"]
    parts = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
        f'width="{cw}" height="{ch}" viewBox="0 0 {cw} {ch}">',
        f'<rect width="{cw}" height="{ch}" fill="white"/>',
    ]
    for panel in layout.get("panels", []):
        src = panel_files[panel["file_key"]]
        # Prefer PNG sibling if compositor already made one; else note path
        parts.append(
            f'  <image x="{panel["x"]}" y="{panel["y"]}" width="{panel["w"]}" height="{panel["h"]}" '
            f'xlink:href="{src.as_posix()}" preserveAspectRatio="xMidYMid meet"/>'
        )
        if panel.get("letter"):
            lx = panel.get("letter_x", panel["x"] - 10)
            ly = panel.get("letter_y", panel["y"] + 12)
            parts.append(
                f'  <text x="{lx}" y="{ly}" font-family="Arial" font-size="12" font-weight="bold">'
                f'{panel["letter"]}</text>'
            )
    parts.append("</svg>")
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text("\n".join(parts) + "\n", encoding="utf-8")
    return out_svg

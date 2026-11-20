"""Shared matplotlib style of the manuscript figures.

Figures are drawn at print size (7.1 in wide) with 7-pt DejaVu Sans text and bold
lowercase panel letters. Each colour family has one meaning across the paper:
depth (depth_color), gain (gain_shades), network or sample size (size_shades), the
two environments or example units (ENV_COLORS), position on a ring (POSITION_CMAP),
data vs model (DATA_COLOR, MODEL_COLOR), and grey dashed references (REF_STYLE).
"""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, Polygon

FIG_WIDTH_IN = 7.1
FONT_SIZE = 7.0
LABEL_SIZE = 7.5
TITLE_SIZE = 7.5
LEGEND_SIZE = 6.5
LETTER_SIZE = 12.0
LINE_WIDTH = 1.1
FILL_ALPHA = 0.5

# Depth: reversed viridis (shallow = yellow-green, deep = purple), without the palest
# yellow so that shallow layers stay visible on white.
DEPTH_CMAP = LinearSegmentedColormap.from_list(
    "depth", plt.get_cmap("viridis")(np.linspace(0.92, 0.0, 256)))
LAYER_RANGE = (1, 10)
GAIN_CMAP = plt.get_cmap("Reds")
SIZE_CMAP = plt.get_cmap("Greys")
DATA_CMAP = plt.get_cmap("Blues")
MODEL_CMAP = plt.get_cmap("Oranges")
DATA_COLOR = DATA_CMAP(0.8)
MODEL_COLOR = MODEL_CMAP(0.6)
ENV_COLORS = ("0.1", "#F29B00")          # environment (or unit) 1 and 2
TRACE_COLORS = ENV_COLORS
ENV_CMAPS = (                             # light to dark, for position within each environment
    LinearSegmentedColormap.from_list("env1", ["0.8", "0.1"]),
    LinearSegmentedColormap.from_list("env2", ["#FDE3A7", "#F29B00", "#B36200"]),
)
POSITION_CMAP = plt.get_cmap("twilight_shifted")
RATE_CMAP = "inferno"
LOSS_CMAP = "Greys"
REF_COLOR = "0.6"
REF_STYLE = dict(color=REF_COLOR, lw=0.9, ls=(0, (3, 1.5)))


def _shades(cmap, n: int, lo: float, hi: float):
    return [cmap(v) for v in (np.linspace(lo, hi, n) if n > 1 else [hi])]


DEPTH_MAX = 30               # deepest layer shown in the paper


def depth_value(depth: float) -> float:
    """Position of a depth on the colour scale, in [0, 1].

    Layers 1-10 span 70% of the range linearly, so that neighbouring layers stay
    distinguishable; deeper layers share the remaining 30% on a log scale."""
    d = max(float(depth), 1.0)
    t = 0.7 * (d - 1.0) / 9.0 if d <= 10 else 0.7 + 0.3 * np.log(d / 10.0) / np.log(DEPTH_MAX / 10.0)
    return float(np.clip(t, 0.0, 1.0))


def depth_color(depth: float, lo=None, hi=None):
    """Colour of a layer, the same in every figure (``lo`` and ``hi`` are ignored)."""
    return DEPTH_CMAP(depth_value(depth))


def layer_color(layer: float, lo=None, hi=None):
    """Same as depth_color."""
    return depth_color(layer)


def depth_strip(cax, lo: float, hi: float, ticks, label: str = "Layer"):
    """Horizontal colour strip of depth_color() for layers lo..hi, used as a legend."""
    layers = np.linspace(lo, hi, 256)
    cax.imshow(np.array([depth_color(L) for L in layers])[None, :, :], aspect="auto",
               extent=(lo, hi, 0, 1), interpolation="bilinear")
    cax.set_yticks([]); cax.set_xticks(ticks)
    cax.set_xlabel(label, labelpad=1)
    cax.tick_params(length=2, pad=1)
    for sp_ in cax.spines.values():
        sp_.set_visible(False)


def gain_shades(n: int):
    """n gain colours, from low (light) to high (dark) gain."""
    return _shades(GAIN_CMAP, n, 0.45, 0.95)


def size_shades(n: int):
    """n size colours, from small (light) to large (dark)."""
    return _shades(SIZE_CMAP, n, 0.4, 0.95)


def data_shades(n: int):
    """n data colours, light to dark."""
    return _shades(DATA_CMAP, n, 0.5, 0.9)


def model_shades(n: int):
    """n model colours, light to dark, matching data_shades(n)."""
    return _shades(MODEL_CMAP, n, 0.4, 0.8)


def darker(color, factor: float = 0.6):
    """Same hue, darker."""
    r, g, b, *_ = mpl.colors.to_rgba(color)
    return (r * factor, g * factor, b * factor)


def apply() -> None:
    """Set the rcParams of the manuscript figures."""
    sns.set_style("ticks")
    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "font.size": FONT_SIZE,
        "axes.labelsize": LABEL_SIZE,
        "axes.titlesize": TITLE_SIZE,
        "axes.titlepad": 3.0,
        "axes.labelpad": 2.0,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "xtick.labelsize": FONT_SIZE,
        "ytick.labelsize": FONT_SIZE,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.pad": 1.5,
        "ytick.major.pad": 1.5,
        "legend.fontsize": LEGEND_SIZE,
        "legend.frameon": False,
        "legend.handlelength": 1.8,
        "legend.borderaxespad": 0.2,
        "lines.linewidth": LINE_WIDTH,
        "patch.linewidth": 0.0,
        "image.interpolation": "nearest",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.dpi": 100,
        "savefig.dpi": 600,           # resolution of rasterised artists inside the PDF
        "savefig.bbox": "standard",   # keep the exact print size
    })


def figure(height_in: float, width_in: float = FIG_WIDTH_IN):
    """New figure and a function add(x, top, w, h) that places axes in inches from the top-left."""
    fig = plt.figure(figsize=(width_in, height_in))

    def add(x, top, w, h, **kw):
        return fig.add_axes((x / width_in, 1 - (top + h) / height_in, w / width_in, h / height_in), **kw)

    return fig, add


def letter_at(fig, x: float, y: float, letter: str) -> None:
    """Panel letter at figure coordinates (fractions)."""
    fig.text(x, y, letter, fontsize=LETTER_SIZE, fontweight="bold", ha="left", va="bottom")


def letter_in(fig, x_in: float, top_in: float, letter: str) -> None:
    """Panel letter at (x, top) inches from the top-left."""
    w, h = fig.get_size_inches()
    letter_at(fig, x_in / w, 1 - top_in / h, letter)


def row_label(fig, x_in: float, top_in: float, h_in: float, text: str, **kw) -> None:
    """Vertical label centred on a row of height h_in starting at top_in (inches)."""
    w, h = fig.get_size_inches()
    kw = {"fontsize": 8, "rotation": 90, "ha": "left", "va": "center", **kw}
    fig.text(x_in / w, 1 - (top_in + 0.5 * h_in) / h, text, **kw)


def pi_ticks(ax, axis: str = "x", maximum: float = np.pi) -> None:
    """Ticks at 0, max/2 and max, labelled in units of pi."""
    ticks = [0.0, maximum / 2, maximum]
    if np.isclose(maximum, np.pi):
        labels = ["0", r"$\pi/2$", r"$\pi$"]
    elif np.isclose(maximum, np.pi / 2):
        labels = ["0", r"$\pi/4$", r"$\pi/2$"]
    elif np.isclose(maximum, np.pi**2 / 4):
        labels = ["0", r"$\pi^2/8$", r"$\pi^2/4$"]
    else:
        labels = [f"{t:.2g}" for t in ticks]
    (ax.set_xticks if axis == "x" else ax.set_yticks)(ticks, labels)


def filled_trace(ax, x, y, color, floor: float = 0.0, lw: float = 0.9, alpha: float = FILL_ALPHA, **kw):
    """A curve with the area under it filled in the same colour."""
    ax.fill_between(x, floor, y, color=color, alpha=alpha, lw=0, **kw)
    ax.plot(x, y, color=color, lw=lw, **kw)


def colorbar_strip(cax, cmap, lo, hi, ticks, label=None, orientation="horizontal"):
    """Thin gradient strip used as a colour legend."""
    grad = np.linspace(lo, hi, 256)[None, :]
    if orientation == "horizontal":
        cax.imshow(grad, aspect="auto", cmap=cmap, extent=(lo, hi, 0, 1), interpolation="bilinear")
        cax.set_yticks([]); cax.set_xticks(ticks)
        if label:
            cax.set_xlabel(label, labelpad=1)
    else:
        cax.imshow(grad.T[::-1], aspect="auto", cmap=cmap, extent=(0, 1, lo, hi), interpolation="bilinear")
        cax.set_xticks([]); cax.set_yticks(ticks)
        if label:
            cax.set_ylabel(label, labelpad=1)
    cax.tick_params(length=2, pad=1)
    for s in cax.spines.values():
        s.set_visible(False)


def _glyph(ax, x0, y0, r, kind, color):
    gx = np.linspace(-0.65 * r, 0.65 * r, 40)
    if kind == "tanh":
        gy = 0.5 * r * np.tanh(5 * gx / r)
    elif kind == "relu":
        gy = np.maximum(gx, 0) - 0.3 * r
    elif kind == "softplus":
        gy = 0.25 * r * np.log1p(np.exp(6 * gx / r)) / 1.2 - 0.35 * r
    else:
        return
    ax.plot(x0 + gx, y0 + gy, color=color, lw=0.7, zorder=4, solid_capstyle="round")


def draw_network(ax, layers=(1, 2, None, 10), n_units=6, n_inputs=3,
                 input_labels=(r"$u_1$", r"$u_2$", r"$\vdots$"), depth_range=LAYER_RANGE,
                 unit_color=None, glyph="tanh", last_glyph=None, record=False, out_stubs=True,
                 edge_p=0.45, height=3.6, spacing=1.0, r=0.2, seed=4, layer_labels=True,
                 edge_color="0.15", edge_lw=0.45, random_stubs=False):
    """Cartoon of a feed-forward network.

    ``layers`` are the layer numbers drawn as columns (None draws an ellipsis). Units are
    coloured by depth unless ``unit_color`` is given (``depth_range`` is not used). The top
    unit of each column shows the transfer function ``glyph``, or ``last_glyph`` for the
    last column; ``record=True`` adds an electrode on the last column. ``random_stubs=True``
    gives each unit next to the ellipsis 2-3 stubs at random angles instead of a symmetric
    pair (drawn from a separate random stream, so the other edges do not change). Returns the
    column positions and unit heights, for adding labels in data coordinates.
    """
    rng = np.random.default_rng(seed)
    stub_rng = np.random.default_rng(seed + 1)

    def stub_offsets():
        if not random_stubs:
            return (-0.12, 0.12)
        slots = stub_rng.choice(np.linspace(-0.32, 0.32, 7), stub_rng.integers(2, 4), replace=False)
        return slots + stub_rng.uniform(-0.03, 0.03, len(slots))

    ys_h = np.linspace(0.0, height, n_units)
    ys_in = np.linspace(0.75 * height, 0.25 * height, n_inputs)   # u_1 on top
    cols = [("in", 0.0)]
    x = 0.0
    for L in layers:
        x += spacing * (0.75 if (L is None or cols[-1][0] is None) else 1.0)
        cols.append((L, x))
    ys = {i: (ys_in if c[0] == "in" else ys_h) for i, c in enumerate(cols)}

    def edge(xa, ya, xb, yb):
        ax.plot([xa, xb], [ya, yb], color=edge_color, lw=edge_lw, zorder=1, solid_capstyle="round")

    for i in range(len(cols) - 1):
        (La, xa), (Lb, xb) = cols[i], cols[i + 1]
        if La is None or Lb is None:                     # short stubs next to an ellipsis
            if La is not None:
                for y in ys[i]:
                    for dy in stub_offsets():
                        edge(xa + r, y, xa + r + 0.28 * spacing, y + dy)
            if Lb is not None:
                for y in ys[i + 1]:
                    for dy in stub_offsets():
                        edge(xb - r - 0.28 * spacing, y + dy, xb - r, y)
            continue
        for ya in ys[i]:
            for yb in ys[i + 1]:
                if rng.random() < edge_p:
                    edge(xa + r, ya, xb - r, yb)

    for i, (L, xc) in enumerate(cols):
        if L is None:
            ax.text(xc, ys_h.mean(), r"$\cdots$", ha="center", va="center", fontsize=10)
            if layer_labels:
                ax.text(xc, -0.45, r"$\cdots$", ha="center", va="top", fontsize=7)
            continue
        if L == "in":
            for y, lab in zip(ys[i], input_labels):
                ax.add_patch(Circle((xc, y), r, fc="white", ec="0.1", lw=0.8, zorder=2))
                ax.text(xc - r - 0.12, y, lab, ha="right", va="center", fontsize=7.5)
            continue
        color = unit_color if unit_color is not None else depth_color(L)
        for y in ys[i]:
            ax.add_patch(Circle((xc, y), r, fc=color, ec="0.1", lw=0.8, zorder=2))
        lum = 0.299 * mpl.colors.to_rgb(color)[0] + 0.587 * mpl.colors.to_rgb(color)[1] + 0.114 * mpl.colors.to_rgb(color)[2]
        kind = last_glyph if (last_glyph and i == len(cols) - 1) else glyph
        _glyph(ax, xc, ys[i][-1], r, kind, "white" if lum < 0.5 else "0.1")
        if layer_labels:
            ax.text(xc, -0.45, str(L), ha="center", va="top", fontsize=7)

    x_last = cols[-1][1]
    if out_stubs and not record:
        for y in ys_h:
            for dy in (-0.12, 0.0, 0.12):
                edge(x_last + r, y, x_last + r + 0.28 * spacing, y + dy)
    if record:                                           # electrode on one unit
        y0 = ys_h[len(ys_h) // 2 - 1]
        ax.plot([x_last + r, x_last + 0.75 * spacing], [y0, y0 - 0.35], color="0.1", lw=0.8, zorder=1)
        tri = Polygon([[x_last + 0.75 * spacing, y0 - 0.15], [x_last + 0.75 * spacing, y0 - 0.75],
                       [x_last + 1.15 * spacing, y0 - 0.45]], closed=True, fc="white", ec="0.1", lw=0.8, zorder=3)
        ax.add_patch(tri)
        ax.text(x_last + 0.95 * spacing, y0 - 0.95, "Record", ha="center", va="top", fontsize=6.5)
    pad = 0.6
    ax.set_xlim(-0.75, x_last + (1.3 * spacing if record else 0.45) + 0.1)
    ax.set_ylim(-1.0 if layer_labels else -pad, height + 0.35)
    ax.set_aspect("equal")
    ax.axis("off")
    return {"cols": cols, "ys": ys, "r": r}


def save(fig, stem: str, png_dpi: int = 300) -> None:
    """Save the figure as stem.pdf and stem.png."""
    fig.savefig(f"{stem}.pdf")
    fig.savefig(f"{stem}.png", dpi=png_dpi)

"""Shared figures matching manuscript Figs. 2e, 2i–m, and 3.

Environment size plays the role of network depth: shorter correlation length
in the model is compared with longer tracks in the data.
"""

from __future__ import annotations

import os
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from scipy.stats import gaussian_kde

from analysis import TunnelStats, detect_fields_model
from load_data import RateMaps

ENV1_COLOR = "0.15"
ENV2_COLOR = "#E69F00"
DATA_COLOR = "0.25"
MODEL_COLOR = "#0072B2"
# Per-dataset colors for the combined data–model paper figure.
NATURE_DATA_COLOR = "#0072B2"
NATURE_MODEL_COLOR = "#56B4E9"
SCIENCE_DATA_COLOR = "#D55E00"
SCIENCE_MODEL_COLOR = "#E69F00"
FIELD_THRESHOLD = 0.2
N_EXAMPLE_NEURONS = 2
N_STACKED = 3


def set_style() -> None:
    sns.set_style("white")
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
    })


def condition_colors(lengths: Sequence[int]):
    palette = sns.color_palette("colorblind", n_colors=max(3, len(lengths)))
    return {int(L): palette[i] for i, L in enumerate(lengths)}


def save_fig(fig: plt.Figure, folder: str, name: str) -> None:
    os.makedirs(folder, exist_ok=True)
    pdf = os.path.join(folder, f"{name}.pdf")
    png = os.path.join(folder, f"{name}.png")
    fig.savefig(pdf, dpi=200)
    fig.savefig(png, dpi=200)
    print(f"  saved {pdf}")
    print(f"  saved {png}")


def _despine(ax) -> None:
    sns.despine(ax=ax)
    ax.tick_params(axis="both", which="both", length=4, width=0.8)


def _for_plot(r: np.ndarray) -> np.ndarray:
    y = np.asarray(r, dtype=float).copy()
    y[~np.isfinite(y)] = 0.0
    return y


def _max_norm(r: np.ndarray) -> np.ndarray:
    y = _for_plot(r)
    peak = float(np.max(y)) if y.size else 0.0
    if not np.isfinite(peak) or peak <= 0:
        return y
    return y / peak


def occupied_xlim(maps: RateMaps) -> tuple[float, float]:
    covered = np.isfinite(maps.rates).any(axis=0)
    if not np.any(covered):
        return float(maps.x[0]), float(maps.x[-1])
    idx = np.flatnonzero(covered)
    return float(maps.x[idx[0]]), float(maps.x[idx[-1]])


def _cell_title(cell: Any) -> str:
    s = str(cell)
    if len(s) > 22:
        return "…" + s[-20:]
    return s


def _score_cell(dirs: dict[int, np.ndarray], x: np.ndarray) -> float:
    score = 0.0
    for r in dirs.values():
        fld = detect_fields_model(r, x, r_th=FIELD_THRESHOLD)
        score += fld.n_fields * np.log10(max(fld.peak_hz, 1e-3))
    return score


def select_example_cells(maps: RateMaps, n: int = N_EXAMPLE_NEURONS) -> list[tuple[Any, dict[int, np.ndarray]]]:
    scored = []
    for cell, dirs in maps.by_cell().items():
        scored.append((_score_cell(dirs, maps.x), cell, dirs))
    scored.sort(key=lambda t: t[0], reverse=True)
    return [(cell, dirs) for _, cell, dirs in scored[:n]]


def select_tracked_cells(
    tunnels: dict[int, RateMaps],
    n: int = N_EXAMPLE_NEURONS,
    length_order: Sequence[int] = (),
) -> list[Any]:
    """Cells recorded at every track length, ranked on the longest track."""
    lengths = [int(L) for L in (length_order or sorted(tunnels))]
    common = None
    for L in lengths:
        ids = {str(c) for c in tunnels[L].cell_id}
        common = ids if common is None else common & ids
    if not common:
        return [c for c, _ in select_example_cells(tunnels[lengths[-1]], n)]
    long = tunnels[lengths[-1]]
    grouped = {str(k): v for k, v in long.by_cell().items()}
    scored = []
    for cid in common:
        dirs = grouped.get(cid)
        if not dirs:
            continue
        scored.append((_score_cell(dirs, long.x), cid))
    scored.sort(key=lambda t: t[0], reverse=True)
    return [cid for _, cid in scored[:n]]


def _hist_overlay(ax, values_by_L: dict[int, np.ndarray], bins, colors, xlabel: str) -> None:
    for L, color in colors.items():
        if L not in values_by_L:
            continue
        v = np.asarray(values_by_L[L], dtype=float)
        v = v[np.isfinite(v)]
        if v.size == 0:
            continue
        ax.hist(v, bins=bins, density=True, histtype="step", lw=1.6, color=color, label=f"{L:.0f} m")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("density")
    _despine(ax)


def _infer_dx(v: np.ndarray, dx: float | None = None) -> float:
    if dx is not None and np.isfinite(dx) and dx > 1e-9:
        return float(dx)
    v = np.sort(np.unique(np.round(np.asarray(v, dtype=float), 8)))
    v = v[np.isfinite(v) & (v > 0)]
    if v.size < 2:
        return 0.05
    diffs = np.diff(v)
    diffs = diffs[diffs > 1e-9]
    return float(np.min(diffs)) if diffs.size else 0.05


def _dx_hist_edges(dx: float, xmax: float, target_bins: int = 28) -> np.ndarray:
    """Edges on a grid of integer multiples of Δx, ~target_bins over [0, xmax]."""
    dx = max(float(dx), 1e-9)
    xmax = max(float(xmax), dx)
    k = max(1, int(round((xmax / target_bins) / dx)))
    width = k * dx
    n = max(int(np.ceil(xmax / width)), 1)
    return np.arange(n + 1, dtype=float) * width


def _stored_bin_m(stats: dict[str, np.ndarray]) -> float | None:
    values = np.asarray(stats.get("bin_m", []), dtype=float).ravel()
    if values.size and np.isfinite(values[0]) and values[0] > 0:
        return float(values[0])
    return None


def _length_hist_edges(
    values: list[np.ndarray],
    dx_values: list[float | None],
    xmax: float,
    target_bins: int = 18,
) -> np.ndarray:
    """Bin lengths on the measurement grid so discrete widths do not skip bins."""
    quanta = [float(dx) for dx in dx_values if dx is not None and np.isfinite(dx) and dx > 0]
    for values_i in values:
        y = np.asarray(values_i, dtype=float)
        y = y[np.isfinite(y) & (y > 0)]
        if y.size >= 2:
            quanta.append(_infer_dx(y))
    dx = max(quanta) if quanta else 0.05
    xmax = max(float(xmax), dx)
    group = max(1, int(np.ceil((xmax / max(int(target_bins), 1)) / dx)))
    step = group * dx
    n = max(int(np.ceil((xmax + 0.5 * step) / step)), 1)
    return (np.arange(n + 1, dtype=float) - 0.5) * step


def _reflected_kde(v: np.ndarray, x: np.ndarray, dx: float) -> np.ndarray | None:
    """Gaussian KDE on [0, ∞) with bandwidth at least Δx; reflect at zero."""
    if v.size < 5:
        return None
    std = float(np.std(v, ddof=1))
    if not np.isfinite(std) or std < 1e-12:
        return None
    factor = max(float(v.size) ** (-0.2), dx / std)
    try:
        kde = gaussian_kde(v, bw_method=factor)
    except (np.linalg.LinAlgError, ValueError):
        return None
    return kde(x) + kde(-x)


def _length_density_overlay(
    ax,
    values_by_L: dict[int, np.ndarray],
    dx_by_L: dict[int, float],
    xmax: float,
    colors: dict[int, Any],
    xlabel: str,
) -> None:
    """KDE of field/gap lengths; bandwidth and fallback hist edges lock to Δx."""
    xmax = max(float(xmax), 1e-6)
    x_grid = np.linspace(0.0, xmax, 400)
    y_max = 0.0
    for L, color in colors.items():
        if L not in values_by_L:
            continue
        v = np.asarray(values_by_L[L], dtype=float)
        v = v[np.isfinite(v) & (v >= 0)]
        if v.size == 0:
            continue
        dx = _infer_dx(v, dx_by_L.get(L))
        y = _reflected_kde(v, x_grid, dx)
        label = f"{L:.0f} m"
        if y is not None:
            ax.plot(x_grid, y, color=color, lw=1.9, label=label, zorder=3)
            y_max = max(y_max, float(np.max(y)))
            continue
        counts, _, _ = ax.hist(
            v, bins=_dx_hist_edges(dx, xmax), density=True, histtype="step",
            lw=1.5, color=color, zorder=2, label=label,
        )
        if counts.size:
            y_max = max(y_max, float(np.max(counts)))
    ax.set_xlim(0.0, xmax)
    if y_max > 0:
        ax.set_ylim(0.0, 1.12 * y_max)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("density")
    _despine(ax)


def _single_hist(ax, values: np.ndarray, bins, color: str, label: str, lw: float = 1.7) -> None:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return
    ax.hist(v, bins=bins, density=True, histtype="step", lw=lw, color=color, label=label)


def _single_length_density(ax, values: np.ndarray, dx: float, xmax: float, color: str, label: str) -> None:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v) & (v >= 0)]
    if v.size == 0:
        return
    xmax = max(float(xmax), 1e-6)
    x_grid = np.linspace(0.0, xmax, 400)
    dx_use = _infer_dx(v, dx)
    y = _reflected_kde(v, x_grid, dx_use)
    if y is not None:
        ax.plot(x_grid, y, color=color, lw=1.9, label=label, zorder=3)
        return
    ax.hist(
        v, bins=_dx_hist_edges(dx_use, xmax), density=True, histtype="step",
        lw=1.5, color=color, label=label, zorder=2,
    )


def plot_data_model_hist_row(
    axes,
    data: dict[str, np.ndarray],
    model: dict[str, np.ndarray],
    *,
    row_label: str,
    data_color: str = DATA_COLOR,
    model_color: str = MODEL_COLOR,
    show_legend: bool = True,
    legend_labels: tuple[str, str] = ("data", "model"),
    log_xlabel: str = r"$\log_{10}$ firing rate",
    log_title: str = "(m) Log firing rate",
    log_xlim: tuple[float, float] | None = None,
) -> None:
    """Five Fig. 2i–m panels: data vs model for one environment."""
    dlab, mlab = legend_labels

    _single_hist(axes[0], data["coverage"], np.linspace(0, 1, 22), data_color, dlab)
    _single_hist(axes[0], model["coverage"], np.linspace(0, 1, 22), model_color, mlab)
    axes[0].set_xlabel("Coverage")
    axes[0].set_ylabel(f"{row_label}\ndensity")
    axes[0].set_title("(i) Coverage")
    if show_legend:
        axes[0].legend(frameon=False, loc="upper right", fontsize=7)
    _despine(axes[0])

    max_nf = 1
    for arr in (data["n_fields"], model["n_fields"]):
        v = np.asarray(arr, dtype=float)
        v = v[np.isfinite(v)]
        if v.size:
            max_nf = max(max_nf, int(np.nanmax(v)))
    nf_bins = np.arange(-0.5, max(max_nf + 1.5, 8), 1)
    _single_hist(axes[1], data["n_fields"], nf_bins, data_color, dlab)
    _single_hist(axes[1], model["n_fields"], nf_bins, model_color, mlab)
    axes[1].set_xlabel("# fields")
    axes[1].set_ylabel("density")
    axes[1].set_title("(j) Fields per unit")
    _despine(axes[1])

    width_max = 1.0
    for arr in (data["widths"], model["widths"]):
        v = np.asarray(arr, dtype=float)
        v = v[np.isfinite(v)]
        if v.size:
            width_max = max(width_max, float(np.nanpercentile(v, 97)))
    w_bins = _length_hist_edges(
        [data["widths"], model["widths"]],
        [_stored_bin_m(data), _stored_bin_m(model)],
        width_max,
    )
    _single_hist(axes[2], data["widths"], w_bins, data_color, dlab)
    _single_hist(axes[2], model["widths"], w_bins, model_color, mlab)
    axes[2].set_xlim(0.0, width_max)
    axes[2].set_xlabel("Field width (m)")
    axes[2].set_ylabel("density")
    axes[2].set_title("(k) Field width")
    _despine(axes[2])

    gap_max = 1.0
    for arr in (data["gaps"], model["gaps"]):
        v = np.asarray(arr, dtype=float)
        v = v[np.isfinite(v)]
        if v.size:
            gap_max = max(gap_max, float(np.nanpercentile(v, 97)))
    g_bins = _length_hist_edges(
        [data["gaps"], model["gaps"]],
        [_stored_bin_m(data), _stored_bin_m(model)],
        gap_max,
        target_bins=22,
    )
    _single_hist(axes[3], data["gaps"], g_bins, data_color, dlab)
    _single_hist(axes[3], model["gaps"], g_bins, model_color, mlab)
    axes[3].set_xlim(0.0, gap_max)
    axes[3].set_xlabel("Gap width (m)")
    axes[3].set_ylabel("density")
    axes[3].set_title("(l) Gap width")
    _despine(axes[3])

    if log_xlim is not None:
        log_lo, log_hi = float(log_xlim[0]), float(log_xlim[1])
    else:
        log_chunks = []
        for arr in (data["log_activity"], model["log_activity"]):
            v = np.asarray(arr, dtype=float)
            v = v[np.isfinite(v)]
            if v.size:
                log_chunks.append(v)
        if log_chunks:
            allv = np.concatenate(log_chunks)
            log_lo = float(np.nanpercentile(allv, 2))
            log_hi = float(np.nanpercentile(allv, 98))
            if log_hi <= log_lo:
                log_hi = log_lo + 0.5
        else:
            log_lo, log_hi = -2.0, 0.0
    log_bins = np.linspace(log_lo, log_hi, 36)
    _single_hist(axes[4], data["log_activity"], log_bins, data_color, dlab)
    _single_hist(axes[4], model["log_activity"], log_bins, model_color, mlab)
    axes[4].set_xlim(log_lo, log_hi)
    axes[4].set_xlabel(log_xlabel)
    axes[4].set_ylabel("density")
    axes[4].set_title(log_title)
    _despine(axes[4])


def plot_fig2e(
    tunnels: dict[int, RateMaps],
    folder: str,
    name: str,
    title: str,
    length_order: Sequence[int],
    env_labels: tuple[str, str] = ("Env. 1", "Env. 2"),
    track_cells: bool = False,
) -> None:
    """Two example neurons, two environments overlaid, max-normalized (Fig. 2e)."""
    lengths = [int(L) for L in length_order if int(L) in tunnels]
    n_rows = max(1, len(lengths))
    if track_cells:
        cell_ids = select_tracked_cells(tunnels, n=N_EXAMPLE_NEURONS, length_order=lengths)
    else:
        cell_ids = None
    n_cols = N_EXAMPLE_NEURONS
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(7.4, 2.15 * n_rows), squeeze=False)
    styles = [(ENV1_COLOR, env_labels[0]), (ENV2_COLOR, env_labels[1])]

    for row, L in enumerate(lengths):
        maps = tunnels[L]
        grouped = {str(k): v for k, v in maps.by_cell().items()}
        if cell_ids is None:
            examples = select_example_cells(maps, n=n_cols)
        else:
            examples = []
            for cid in cell_ids:
                dirs = grouped.get(str(cid))
                if dirs is None:
                    continue
                examples.append((cid, dirs))
        x0, x1 = occupied_xlim(maps)
        for col in range(n_cols):
            ax = axes[row, col]
            if col >= len(examples):
                ax.axis("off")
                continue
            cell, dirs = examples[col]
            keys = sorted(dirs)
            for k, (color, label) in zip(keys, styles):
                ax.plot(
                    maps.x, _max_norm(dirs[k]), color=color, lw=1.35,
                    label=label if (row == 0 and col == 0) else None,
                )
            ax.set_xlim(x0, x1)
            ax.set_ylim(-0.05, 1.08)
            ax.set_yticks([0, 1])
            if row == 0 or not track_cells:
                ax.set_title(_cell_title(cell), fontsize=8)
            if col == 0:
                ax.set_ylabel(f"{L:.0f} m\nresponse / max")
            else:
                ax.set_yticklabels([])
            if row == n_rows - 1:
                ax.set_xlabel("Position (m)")
            _despine(ax)
    axes[0, 0].legend(frameon=False, loc="upper right", fontsize=7)
    fig.suptitle(title, fontsize=11, y=1.02)
    fig.tight_layout()
    save_fig(fig, folder, name)
    plt.close(fig)


def plot_fig2im(
    stats: dict[int, TunnelStats],
    folder: str,
    name: str,
    title: str,
    length_order: Sequence[int],
) -> None:
    """Coverage, # fields, field width, gap width, log rate (Fig. 2i–m)."""
    lengths = [int(L) for L in length_order if int(L) in stats]
    colors = condition_colors(lengths)
    fig, axes = plt.subplots(1, 5, figsize=(14.2, 3.15))

    _hist_overlay(axes[0], {L: stats[L].coverage for L in lengths}, np.linspace(0, 1, 22), colors, "Coverage")
    axes[0].set_title("(i) Coverage")
    axes[0].legend(frameon=False, loc="upper right", fontsize=7)

    max_nf = 1
    for L in lengths:
        v = stats[L].n_fields
        if v.size:
            max_nf = max(max_nf, int(np.nanmax(v)))
    _hist_overlay(
        axes[1], {L: stats[L].n_fields for L in lengths},
        np.arange(-0.5, max(max_nf + 1.5, 8), 1), colors, "# fields",
    )
    axes[1].set_title("(j) Fields per unit")

    width_max, gap_max = 1.0, 1.0
    for L in lengths:
        w = stats[L].widths
        g = stats[L].gaps
        if w.size and np.isfinite(w).any():
            width_max = max(width_max, float(np.nanpercentile(w[np.isfinite(w)], 97)))
        if g.size and np.isfinite(g).any():
            gap_max = max(gap_max, float(np.nanpercentile(g[np.isfinite(g)], 97)))
    _hist_overlay(
        axes[2], {L: stats[L].widths for L in lengths},
        np.linspace(0.0, width_max, 28), colors, "Field width (m)",
    )
    axes[2].set_title("(k) Field width")
    _hist_overlay(
        axes[3], {L: stats[L].gaps for L in lengths},
        np.linspace(0.0, gap_max, 28), colors, "Gap width (m)",
    )
    axes[3].set_title("(l) Gap width")

    log_lo, log_hi = -2.0, 2.0
    for L in lengths:
        v = stats[L].log_activity
        v = v[np.isfinite(v)]
        if v.size:
            log_lo = min(log_lo, float(np.nanpercentile(v, 2)))
            log_hi = max(log_hi, float(np.nanpercentile(v, 98)))
    log_lo = max(log_lo, -4.0)
    _hist_overlay(
        axes[4], {L: stats[L].log_activity for L in lengths},
        np.linspace(log_lo, log_hi, 36), colors, r"$\log_{10}$ firing rate",
    )
    axes[4].set_title("(m) Log firing rate")

    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    save_fig(fig, folder, name)
    plt.close(fig)


def _plot_stacked_maps(ax, maps: RateMaps, idx: np.ndarray, color: str) -> None:
    idx = np.asarray(idx, dtype=int)[:N_STACKED]
    x0, x1 = occupied_xlim(maps)
    row_gap = 1.35
    for k, i in enumerate(idx):
        floor = row_gap * k
        y = _max_norm(maps.rates[i]) + floor
        ax.fill_between(maps.x, floor, y, color=color, alpha=0.22, linewidth=0, zorder=2)
        ax.plot(maps.x, y, color=color, lw=1.4, zorder=3, solid_capstyle="butt")
    n = max(len(idx), 1)
    ax.set_ylim(-0.12, row_gap * (n - 1) + 1.12)
    ax.set_xlim(x0, x1)
    ax.set_yticks([])
    ax.set_xlabel("Position (m)")
    _despine(ax)


def plot_fig3(
    tunnels: dict[int, RateMaps],
    stats: dict[int, TunnelStats],
    folder: str,
    name: str,
    title: str,
    length_order: Sequence[int],
) -> None:
    """Fig. 3 analog: ρ(Δx), half-width, samples, n_fields / width / gaps."""
    lengths = [int(L) for L in length_order if int(L) in tunnels and int(L) in stats]
    colors = condition_colors(lengths)
    fig = plt.figure(figsize=(12.6, 8.4))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.05, 1.0, 1.0], hspace=0.42, wspace=0.32)
    ax_c = fig.add_subplot(gs[0, 0])
    ax_d = fig.add_subplot(gs[0, 1])
    ax_w = fig.add_subplot(gs[0, 2])
    ax_e = fig.add_subplot(gs[1, 0:2])
    ax_f = fig.add_subplot(gs[1, 2])
    ax_g = fig.add_subplot(gs[2, 0])
    ax_h = fig.add_subplot(gs[2, 1])
    ax_i = fig.add_subplot(gs[2, 2])

    xmax = 0.0
    for L in lengths:
        st = stats[L]
        ax_c.plot(st.delta_m, st.rho, color=colors[L], lw=2.0, label=f"{L:.0f} m")
        if st.delta_m.size:
            xmax = max(xmax, float(st.delta_m[-1]))
    ax_c.axhline(0.5, color="0.7", ls=":", lw=1)
    ax_c.set_xlim(0, xmax if xmax > 0 else 1)
    ax_c.set_ylim(-0.05, 1.05)
    ax_c.set_xlabel(r"Spatial lag $\Delta x$ (m)")
    ax_c.set_ylabel(r"Population correlation $\rho$")
    ax_c.set_title(r"(c) $\rho(\Delta x)$")
    ax_c.legend(frameon=False, loc="upper right", fontsize=7)
    _despine(ax_c)

    xs = np.arange(len(lengths), dtype=float)
    hw = [stats[L].half_width_m for L in lengths]
    mw = [stats[L].mean_width_m for L in lengths]
    ax_d.plot(xs, hw, "o-", color="#0072B2", lw=2.0, ms=6, mfc="white", mew=1.3, label=r"half-width of $\rho$")
    ax_d.plot(xs, mw, "s--", color="#D55E00", lw=1.8, ms=5, mfc="white", mew=1.3, label="mean field width")
    ax_d.set_xticks(xs, [f"{L:.0f} m" for L in lengths])
    ax_d.set_ylabel("Length (m)")
    ax_d.set_title(r"(d) Correlation length vs field width")
    ax_d.legend(frameon=False, loc="best", fontsize=7)
    _despine(ax_d)

    nf_mean = [float(np.nanmean(stats[L].n_fields)) for L in lengths]
    ax_w.plot(xs, nf_mean, "o-", color="#009E73", lw=2.0, ms=6, mfc="white", mew=1.3)
    ax_w.set_xticks(xs, [f"{L:.0f} m" for L in lengths])
    ax_w.set_ylabel("Mean # fields")
    ax_w.set_title("Mean fields vs environment size")
    _despine(ax_w)

    L_e, L_f = lengths[0], lengths[-1]
    _plot_stacked_maps(ax_e, tunnels[L_e], stats[L_e].example_idx, colors[L_e])
    ax_e.set_title(f"(e) Example maps, {L_e:.0f} m")
    _plot_stacked_maps(ax_f, tunnels[L_f], stats[L_f].example_idx, colors[L_f])
    ax_f.set_title(f"(f) Example maps, {L_f:.0f} m")

    max_nf = 1
    for L in lengths:
        v = stats[L].n_fields
        if v.size:
            max_nf = max(max_nf, int(np.nanmax(v)))
    _hist_overlay(
        ax_g, {L: stats[L].n_fields for L in lengths},
        np.arange(-0.5, max(max_nf + 1.5, 8), 1), colors, "# fields",
    )
    ax_g.set_title("(g) Fields per unit")
    ax_g.legend(frameon=False, loc="upper right", fontsize=7)

    width_max, gap_max = 1.0, 1.0
    for L in lengths:
        w = stats[L].widths
        g = stats[L].gaps
        if w.size and np.isfinite(w).any():
            width_max = max(width_max, float(np.nanpercentile(w[np.isfinite(w)], 97)))
        if g.size and np.isfinite(g).any():
            gap_max = max(gap_max, float(np.nanpercentile(g[np.isfinite(g)], 97)))
    dx_by_L = {L: stats[L].bin_m for L in lengths}
    _length_density_overlay(
        ax_h, {L: stats[L].widths for L in lengths}, dx_by_L, width_max, colors, "Field width (m)",
    )
    ax_h.set_title("(h) Field width")
    _length_density_overlay(
        ax_i, {L: stats[L].gaps for L in lengths}, dx_by_L, gap_max, colors, "Gap width (m)",
    )
    ax_i.set_title("Gap width")

    fig.suptitle(title, fontsize=11)
    save_fig(fig, folder, name)
    plt.close(fig)


def print_summary(stats: dict[int, TunnelStats], label: str = "track") -> None:
    print(f"\nSummary (median [IQR]); {label}")
    print(f"{label:>8} {'n':>6} {'n_fields':>16} {'width_m':>16} {'gap_m':>16} {'coverage':>16} {'ell_m':>10} {'mean_w':>8}")

    def iqr(v):
        v = np.asarray(v, dtype=float)
        v = v[np.isfinite(v)]
        if v.size == 0:
            return "  nan"
        q = np.percentile(v, [25, 50, 75])
        return f"{q[1]:.2f} [{q[0]:.2f}-{q[2]:.2f}]"

    for L, st in sorted(stats.items()):
        print(
            f"{L:8.0f} {st.n_fields.size:6d} {iqr(st.n_fields):>16} "
            f"{iqr(st.widths):>16} {iqr(st.gaps):>16} {iqr(st.coverage):>16} "
            f"{st.half_width_m:10.2f} {st.mean_width_m:8.2f}"
        )

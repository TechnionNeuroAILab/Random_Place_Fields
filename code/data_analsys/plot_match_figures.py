"""Paper figures from the finished parameter grid search (no re-sweep).

  1. Per-dataset energy slices + reasonableness panels
     -> science_grid_search / nature_grid_search
  2. Longest-environment Fig. 2i-m with data vs winning model
     -> paper_fig2im_data_vs_model
  3. Per-dataset all-condition supplementary summaries
     -> science_supplementary_conditions / nature_supplementary_conditions

Existing all-length fig2im PNGs stay as supplementary as-is.

    python code/data_analsys/plot_match_figures.py
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from analysis import analyze_tunnel, collect_field_stats, choose_example_indices
from load_data import RateMaps, project_root
from match_params import (
    BETA_RATE,
    SIGMA_B,
    _track_x,
    default_config,
    load_or_build_targets,
    out_dir,
    simulate_length,
    summarize_maps,
)
from model_kernel import (
    input_correlation,
    layer_correlation,
    rate_maps_from_preact,
    rho_lookup_table,
    sample_preactivations,
    var_sequence,
)
from paper_plots import (
    DATA_COLOR,
    MODEL_COLOR,
    NATURE_DATA_COLOR,
    NATURE_MODEL_COLOR,
    SCIENCE_DATA_COLOR,
    SCIENCE_MODEL_COLOR,
    _plot_stacked_maps,
    condition_colors,
    plot_data_model_hist_row,
    save_fig,
    set_style,
)

N_MODEL_NEURONS = 4096
N_GH = 32
N_EXAMPLE_STACK = 3
DATASET_PALETTE = {
    "ca1_bats": {
        "data": NATURE_DATA_COLOR,
        "model": NATURE_MODEL_COLOR,
        "short": "Nature",
    },
    "rich2014": {
        "data": SCIENCE_DATA_COLOR,
        "model": SCIENCE_MODEL_COLOR,
        "short": "Science",
    },
}
WINNERS = {
    "rich2014": {
        "label": "Science / Rich 2014",
        "fig_prefix": "science",
        # Most fields / narrowest in the 15% family (overall-loss winner is
        # tanh D=8, g=2, η=1.5, rbf 1.5 m).
        "activation": "tanh",
        "layer": 5,
        "gain": 3.0,
        "eta": 1.5,
        "scale_mode": "rbf",
        "scale": 1.5,
        "longest": 48,
    },
    "ca1_bats": {
        "label": "Nature / CA1 bats",
        "fig_prefix": "nature",
        # More fields / narrower than the overall-loss erf D=10, g=3, rbf 30 m.
        "activation": "erf",
        "layer": 6,
        "gain": 3.0,
        "eta": 1.0,
        "scale_mode": "rbf",
        "scale": 15.0,
        "longest": 200,
    },
}


def figs_dir() -> str:
    folder = os.environ.get("PAPER_FIGS_DIR") or os.path.join(HERE, "figs")
    os.makedirs(folder, exist_ok=True)
    return folder


def load_scores(dataset: str) -> list[dict[str, Any]]:
    path = os.path.join(out_dir(), f"{dataset}_scores.csv")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Missing {path}; run match_params.py first.")
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        row = dict(r)
        for key in (
            "gain", "layer", "eta", "scale", "loss",
            "loss_rho", "loss_hw", "loss_nfields", "loss_width", "loss_coverage",
            "model_half_width_m", "model_n_fields_mean",
        ):
            if key in row and row[key] not in ("", None):
                try:
                    row[key] = float(row[key])
                except ValueError:
                    pass
        if "layer" in row:
            row["layer"] = int(float(row["layer"]))
        out.append(row)
    return out


def best_row(rows: list[dict[str, Any]]) -> dict[str, Any]:
    finite = [r for r in rows if np.isfinite(float(r.get("loss", np.nan)))]
    if not finite:
        raise RuntimeError("No finite losses in score table.")
    return min(finite, key=lambda r: float(r["loss"]))


def selected_winner(
    dataset: str, rows: list[dict[str, Any]]
) -> dict[str, Any]:
    """Return the plotted winner, preferring the curated configuration."""
    winner = best_row(rows)
    planned = WINNERS[dataset]
    for row in rows:
        if _match(
            row,
            activation=planned["activation"],
            gain=float(planned["gain"]),
            layer=int(planned["layer"]),
            eta=float(planned["eta"]),
            scale_mode=planned["scale_mode"],
            scale=float(planned["scale"]),
        ):
            return row
    return winner


def _match(r: dict[str, Any], **kwargs) -> bool:
    for k, v in kwargs.items():
        if k not in r:
            return False
        if isinstance(v, float):
            if not np.isfinite(float(r[k])) or abs(float(r[k]) - v) > 1e-9:
                return False
        elif r[k] != v:
            return False
    return True


def slice_loss(rows: list[dict[str, Any]], vary: str, winner: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    fixed = {
        "activation": winner["activation"],
        "gain": float(winner["gain"]),
        "layer": int(winner["layer"]),
        "eta": float(winner["eta"]),
        "scale_mode": winner["scale_mode"],
        "scale": float(winner["scale"]),
    }
    del fixed[vary]
    pts = []
    for r in rows:
        if not _match(r, **fixed):
            continue
        if not np.isfinite(float(r.get("loss", np.nan))):
            continue
        pts.append((float(r[vary]), float(r["loss"])))
    if not pts:
        return np.array([]), np.array([])
    pts.sort(key=lambda t: t[0])
    xs = np.asarray([p[0] for p in pts], dtype=float)
    ys = np.asarray([p[1] for p in pts], dtype=float)
    return xs, ys


def scale_slices(
    rows: list[dict[str, Any]], winner: dict[str, Any]
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    out = {}
    for mode in ("rbf", "arc"):
        pts = []
        for r in rows:
            if not _match(
                r,
                activation=winner["activation"],
                gain=float(winner["gain"]),
                layer=int(winner["layer"]),
                eta=float(winner["eta"]),
                scale_mode=mode,
            ):
                continue
            if not np.isfinite(float(r.get("loss", np.nan))):
                continue
            pts.append((float(r["scale"]), float(r["loss"])))
        pts.sort(key=lambda t: t[0])
        out[mode] = (
            np.asarray([p[0] for p in pts], dtype=float),
            np.asarray([p[1] for p in pts], dtype=float),
        )
    return out


def dg_heatmap(rows: list[dict[str, Any]], activation: str, layers, gains) -> np.ndarray:
    mat = np.full((len(layers), len(gains)), np.nan)
    for i, d in enumerate(layers):
        for j, g in enumerate(gains):
            vals = [
                float(r["loss"])
                for r in rows
                if r["activation"] == activation
                and int(r["layer"]) == int(d)
                and abs(float(r["gain"]) - float(g)) < 1e-9
                and np.isfinite(float(r.get("loss", np.nan)))
            ]
            if vals:
                mat[i, j] = min(vals)
    return mat


def min_loss_by_activation(rows: list[dict[str, Any]]) -> dict[str, float]:
    acts = ("tanh", "erf", "relu", "softplus")
    out = {}
    for act in acts:
        vals = [
            float(r["loss"])
            for r in rows
            if r["activation"] == act and np.isfinite(float(r.get("loss", np.nan)))
        ]
        out[act] = min(vals) if vals else float("nan")
    return out


def sample_model_at_lengths(
    winner: dict[str, Any],
    targets: dict[str, Any],
    *,
    n_neurons: int = N_MODEL_NEURONS,
    n_bins: int = 160,
    seed: int = 0,
    keep_maps_for: int | None = None,
    only_lengths: tuple[int, ...] | None = None,
) -> tuple[dict[int, dict[str, np.ndarray]], dict[int, RateMaps]]:
    activation = winner["activation"]
    gain = float(winner["gain"])
    layer = int(winner["layer"])
    eta = float(winner["eta"])
    mode = winner["scale_mode"]
    scale = float(winner["scale"])
    rho0, rho_l = rho_lookup_table(layer, gain, SIGMA_B, activation, n_gh=N_GH)
    q = float(var_sequence(layer, gain, SIGMA_B, activation, n_gh=N_GH)[-1])
    rng = np.random.default_rng(seed)
    out: dict[int, dict[str, np.ndarray]] = {}
    maps_out: dict[int, RateMaps] = {}
    for L, target in sorted(targets["lengths"].items()):
        L = int(L)
        if only_lengths is not None and L not in only_lengths:
            continue
        n_stat = n_bins
        x = _track_x(target["length_m"], n_stat)
        dx = np.abs(x[:, None] - x[None, :])
        rho0_mat = input_correlation(dx, target["length_m"], mode, scale)
        corr = layer_correlation(rho0_mat, rho0, rho_l)
        corr = 0.5 * (corr + corr.T)
        np.fill_diagonal(corr, 1.0)
        model = simulate_length(
            x, target["length_m"], corr, q, gain, eta, BETA_RATE, n_neurons, rng
        )
        out[L] = model
        print(
            f"  model {L} m: bins={n_stat}, n_fields mean={np.nanmean(model['n_fields']):.2f}, "
            f"half-width={float(model['half_width_m'][0]):.3f} m, "
            f"width med={np.nanmedian(model['widths']) if model['widths'].size else np.nan:.3f} m"
        )
        if keep_maps_for is None or L != int(keep_maps_for):
            continue
        n_fine = int(np.clip(int(target.get("n_bins", n_bins)), 320, 1000))
        x_f = _track_x(target["length_m"], n_fine)
        dx_f = np.abs(x_f[:, None] - x_f[None, :])
        rho0_f = input_correlation(dx_f, target["length_m"], mode, scale)
        corr_f = layer_correlation(rho0_f, rho0, rho_l)
        corr_f = 0.5 * (corr_f + corr_f.T)
        np.fill_diagonal(corr_f, 1.0)
        pre = sample_preactivations(x_f, corr_f, q, n_neurons, rng)
        maps_out[L] = rate_maps_from_preact(
            x_f, pre, target["length_m"], gain, eta, BETA_RATE
        )
        print(f"  overlay maps {L} m: bins={n_fine}")
    return out, maps_out


def log_field_shape(
    maps: RateMaps,
    r_th: float = 0.2,
    min_bins: int = 6,
) -> np.ndarray:
    """Within-field log-rate shape, standardized separately on each map.

    The reference peak is the 95th percentile of positive bins, so one noisy
    sample does not set the scale. Bins above ``r_th`` times that peak are
    scored as ``(log10(rate) - median) / (1.4826 * MAD)``.
    """
    chunks = []
    for row in maps.rates:
        y = np.asarray(row, dtype=float)
        y = y[np.isfinite(y) & (y > 0)]
        if y.size < min_bins:
            continue
        ref = float(np.percentile(y, 95))
        if not np.isfinite(ref) or ref <= 0:
            continue
        field = y[y > r_th * ref]
        if field.size < min_bins:
            continue
        logv = np.log10(field)
        med = float(np.median(logv))
        mad = float(np.median(np.abs(logv - med)))
        scale = 1.4826 * mad
        if not np.isfinite(scale) or scale < 1e-4:
            continue
        chunks.append((logv - med) / scale)
    return np.concatenate(chunks) if chunks else np.array([], dtype=float)


def pick_overlay_examples(fs: dict[str, np.ndarray], n: int) -> list[int]:
    """Prefer peaked, multi-field maps so example traces resemble data."""
    n_fields = np.asarray(fs["n_fields"], dtype=float)
    coverage = np.asarray(fs["coverage"], dtype=float)
    med_cov = (
        float(np.nanmedian(coverage[np.isfinite(coverage)]))
        if np.any(np.isfinite(coverage))
        else 0.1
    )
    score = n_fields - 0.25 * np.abs(coverage - med_cov)
    order = np.argsort(score)[::-1]
    picked: list[int] = []
    for i in order:
        if not np.isfinite(score[i]) or n_fields[i] < 2:
            continue
        picked.append(int(i))
        if len(picked) >= n:
            break
    if len(picked) < n:
        for i in order:
            if int(i) not in picked:
                picked.append(int(i))
            if len(picked) >= n:
                break
    return picked[:n]


def stats_dict_from_tunnel(st) -> dict[str, np.ndarray]:
    return {
        "coverage": np.asarray(st.coverage, dtype=float),
        "n_fields": np.asarray(st.n_fields, dtype=float),
        "widths": np.asarray(st.widths, dtype=float),
        "gaps": np.asarray(st.gaps, dtype=float),
        "log_activity": np.asarray(st.log_activity, dtype=float),
        "bin_m": np.array([float(st.bin_m)], dtype=float),
        "delta_m": np.asarray(st.delta_m, dtype=float),
        "rho": np.asarray(st.rho, dtype=float),
        "half_width_m": np.array([float(st.half_width_m)], dtype=float),
    }


def plot_grid_search_figure(
    dataset: str,
    rows: list[dict[str, Any]],
    targets: dict[str, Any],
    model_by_L: dict[int, dict[str, np.ndarray]],
) -> None:
    meta = WINNERS[dataset]
    winner = selected_winner(dataset, rows)

    cfg = default_config(quick=False)
    fig = plt.figure(figsize=(14.5, 7.2))
    gs = fig.add_gridspec(2, 4, hspace=0.38, wspace=0.32)
    axes = [[fig.add_subplot(gs[i, j]) for j in range(4)] for i in range(2)]

    # (a) loss vs D
    ax = axes[0][0]
    xs, ys = slice_loss(rows, "layer", winner)
    ax.plot(xs, ys, "o-", color="#0072B2", lw=1.8, ms=5, mfc="white", mew=1.2)
    ax.axvline(int(winner["layer"]), color="0.6", ls=":", lw=1)
    ax.plot(int(winner["layer"]), float(winner["loss"]), "o", color="#D55E00", ms=7, zorder=5)
    ax.set_xlabel("Depth D")
    ax.set_ylabel("Loss")
    ax.set_title("(a) Loss vs depth")
    sns.despine(ax=ax)

    # (b) loss vs g
    ax = axes[0][1]
    xs, ys = slice_loss(rows, "gain", winner)
    ax.plot(xs, ys, "o-", color="#0072B2", lw=1.8, ms=5, mfc="white", mew=1.2)
    ax.axvline(float(winner["gain"]), color="0.6", ls=":", lw=1)
    ax.plot(float(winner["gain"]), float(winner["loss"]), "o", color="#D55E00", ms=7, zorder=5)
    ax.set_xlabel("Gain g")
    ax.set_ylabel("Loss")
    ax.set_title("(b) Loss vs gain")
    sns.despine(ax=ax)

    # (c) loss vs eta
    ax = axes[0][2]
    xs, ys = slice_loss(rows, "eta", winner)
    ax.plot(xs, ys, "o-", color="#0072B2", lw=1.8, ms=5, mfc="white", mew=1.2)
    ax.axvline(float(winner["eta"]), color="0.6", ls=":", lw=1)
    ax.plot(float(winner["eta"]), float(winner["loss"]), "o", color="#D55E00", ms=7, zorder=5)
    ax.set_xlabel(r"Threshold $\eta$")
    ax.set_ylabel("Loss")
    ax.set_title(r"(c) Loss vs $\eta$")
    sns.despine(ax=ax)

    # (d) loss vs scale (arc vs rbf)
    ax = axes[0][3]
    scales = scale_slices(rows, winner)
    for mode, color, ls in (("rbf", "#0072B2", "-"), ("arc", "#E69F00", "--")):
        xs, ys = scales[mode]
        if xs.size:
            ax.plot(xs, ys, "o" + ls, color=color, lw=1.7, ms=4.5, mfc="white", mew=1.1, label=mode)
    ax.axvline(float(winner["scale"]), color="0.6", ls=":", lw=1)
    ax.plot(float(winner["scale"]), float(winner["loss"]), "o", color="#D55E00", ms=7, zorder=5)
    ax.set_xlabel("Input scale")
    ax.set_ylabel("Loss")
    ax.set_title("(d) Loss vs scale")
    ax.legend(frameon=False, fontsize=7)
    sns.despine(ax=ax)

    # (e) D x g heatmap for winning phi
    ax = axes[1][0]
    layers = list(cfg.layers)
    gains = list(cfg.gains)
    mat = dg_heatmap(rows, winner["activation"], layers, gains)
    im = ax.imshow(mat, origin="lower", aspect="auto", cmap="viridis_r")
    ax.set_xticks(range(len(gains)), [f"{g:g}" for g in gains])
    ax.set_yticks(range(len(layers)), [str(d) for d in layers])
    # mark winner
    try:
        jw = gains.index(float(winner["gain"]))
        iw = layers.index(int(winner["layer"]))
        ax.plot(jw, iw, "o", color="#D55E00", ms=8, mfc="none", mew=2.0)
    except ValueError:
        pass
    ax.set_xlabel("Gain g")
    ax.set_ylabel("Depth D")
    ax.set_title(f"(e) Min loss, φ={winner['activation']}")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # (f) min loss by activation
    ax = axes[1][1]
    by_act = min_loss_by_activation(rows)
    acts = list(by_act.keys())
    vals = [by_act[a] for a in acts]
    colors = ["#D55E00" if a == winner["activation"] else "#56B4E9" for a in acts]
    ax.bar(range(len(acts)), vals, color=colors, edgecolor="0.3", lw=0.6)
    ax.set_xticks(range(len(acts)), acts)
    ax.set_ylabel("Min loss")
    ax.set_title("(f) Best loss by φ")
    sns.despine(ax=ax)

    # (g) rho data vs model at each length
    ax = axes[1][2]
    lengths = sorted(int(L) for L in targets["lengths"])
    palette = sns.color_palette("colorblind", n_colors=max(3, len(lengths)))
    for i, L in enumerate(lengths):
        target = targets["lengths"][L]
        d_delta = np.asarray(target["delta_m"], dtype=float)
        d_rho = np.asarray(target["rho"], dtype=float)
        if d_rho.size and abs(d_rho[0]) > 1e-12:
            d_rho = d_rho / d_rho[0]
        ax.plot(d_delta, d_rho, color=palette[i], lw=1.7, label=f"{L} m data")
        if L in model_by_L:
            m = model_by_L[L]
            m_delta = np.asarray(m["delta_m"], dtype=float)
            m_rho = np.asarray(m["rho"], dtype=float)
            if m_rho.size and abs(m_rho[0]) > 1e-12:
                m_rho = m_rho / m_rho[0]
            ax.plot(m_delta, m_rho, color=palette[i], lw=1.7, ls="--", alpha=0.9)
    ax.axhline(0.5, color="0.7", ls=":", lw=1)
    xmax = 0.0
    for L in lengths:
        t = targets["lengths"][L]
        if len(t["delta_m"]):
            xmax = max(xmax, min(0.4 * float(t["length_m"]), float(t["delta_m"][-1])))
    ax.set_xlim(0, xmax if xmax > 0 else 1)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel(r"$\Delta x$ (m)")
    ax.set_ylabel(r"$\rho(\Delta x)/\rho(0)$")
    ax.set_title(r"(g) $\rho$: data (solid) / model (dashed)")
    ax.legend(frameon=False, fontsize=6, loc="upper right", ncol=1)
    sns.despine(ax=ax)

    # (h) half-width and mean #fields vs environment size
    ax = axes[1][3]
    ax2 = ax.twinx()
    Ls = lengths
    data_hw = [float(targets["lengths"][L]["half_width_m"]) for L in Ls]
    model_hw = [
        float(model_by_L[L]["half_width_m"][0]) if L in model_by_L else np.nan for L in Ls
    ]
    data_nf = [float(np.nanmean(targets["lengths"][L]["n_fields"])) for L in Ls]
    model_nf = [
        float(np.nanmean(model_by_L[L]["n_fields"])) if L in model_by_L else np.nan for L in Ls
    ]
    x = np.arange(len(Ls), dtype=float)
    ax.plot(x, data_hw, "o-", color=DATA_COLOR, lw=1.8, ms=5, label="data half-width")
    ax.plot(x, model_hw, "s--", color=MODEL_COLOR, lw=1.8, ms=5, mfc="white", mew=1.2, label="model half-width")
    ax2.plot(x, data_nf, "^-", color="#009E73", lw=1.5, ms=5, label="data #fields")
    ax2.plot(x, model_nf, "v--", color="#CC79A7", lw=1.5, ms=5, mfc="white", mew=1.2, label="model #fields")
    ax.set_xticks(x, [f"{L}" for L in Ls])
    ax.set_xlabel("Environment length (m)")
    ax.set_ylabel("Half-width (m)")
    ax2.set_ylabel("Mean # fields")
    ax.set_title("(h) Scale metrics")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, frameon=False, fontsize=6, loc="best")
    sns.despine(ax=ax, right=False)

    fig.suptitle(
        f"{meta['label']} grid search  |  winner: φ={winner['activation']}, "
        f"D={int(winner['layer'])}, g={float(winner['gain']):g}, "
        f"η={float(winner['eta']):g}, {winner['scale_mode']}={float(winner['scale']):g}",
        fontsize=11,
    )
    name = f"{meta['fig_prefix']}_grid_search"
    save_fig(fig, figs_dir(), name)
    plt.close(fig)


def _condition_hist(
    ax,
    values_by_length: dict[int, np.ndarray],
    bins: np.ndarray,
    colors: dict[int, Any],
    xlabel: str,
) -> None:
    for L, color in colors.items():
        values = np.asarray(values_by_length.get(L, []), dtype=float)
        values = values[np.isfinite(values)]
        if values.size:
            ax.hist(
                values,
                bins=bins,
                density=True,
                histtype="step",
                lw=1.7,
                color=color,
                label=f"{L} m",
            )
    ax.set_xlabel(xlabel)
    ax.set_ylabel("density")
    sns.despine(ax=ax)


def _finite_percentile(
    arrays: list[np.ndarray], q: float, default: float
) -> float:
    finite = []
    for values in arrays:
        y = np.asarray(values, dtype=float)
        y = y[np.isfinite(y)]
        if y.size:
            finite.append(y)
    if not finite:
        return float(default)
    return max(float(default), float(np.percentile(np.concatenate(finite), q)))


def plot_supplementary_conditions(
    dataset: str,
    tunnels: dict[int, RateMaps],
    stats: dict[int, Any],
    model_by_L: dict[int, dict[str, np.ndarray]],
    score_rows: list[dict[str, Any]],
) -> None:
    """Fit diagnostics, examples, scaling summaries, and distributions."""
    meta = WINNERS[dataset]
    winner = selected_winner(dataset, score_rows)
    lengths = [
        int(L)
        for L in sorted(tunnels)
        if int(L) in stats and int(L) in model_by_L
    ]
    if not lengths:
        return
    colors = condition_colors(lengths)

    fig = plt.figure(figsize=(15.2, 13.8))
    outer = fig.add_gridspec(
        4, 1, height_ratios=[1.02, 0.92, 1.0, 1.0], hspace=0.52
    )

    # Data examples from the shortest and longest recorded conditions.
    gs_examples = outer[0].subgridspec(1, 2, wspace=0.18)
    for col, L in enumerate((lengths[0], lengths[-1])):
        ax = fig.add_subplot(gs_examples[0, col])
        _plot_stacked_maps(
            ax, tunnels[L], np.asarray(stats[L].example_idx), colors[L]
        )
        letter = "a" if col == 0 else "b"
        ax.set_title(f"({letter}) Data example maps, {L} m")
        if col == 0:
            ax.set_ylabel("Example units\n(max-normalized)")

    # Compact model-selection diagnostics from the full parameter scan.
    gs_fit = outer[1].subgridspec(1, 2, wspace=0.24)
    ax = fig.add_subplot(gs_fit[0, 0])
    cfg = default_config(quick=False)
    layers = list(cfg.layers)
    gains = list(cfg.gains)
    loss_matrix = dg_heatmap(
        score_rows, winner["activation"], layers, gains
    )
    image = ax.imshow(
        loss_matrix, origin="lower", aspect="auto", cmap="viridis_r"
    )
    ax.set_xticks(range(len(gains)), [f"{g:g}" for g in gains])
    ax.set_yticks(range(len(layers)), [str(d) for d in layers])
    try:
        winner_gain = gains.index(float(winner["gain"]))
        winner_layer = layers.index(int(winner["layer"]))
        ax.plot(
            winner_gain,
            winner_layer,
            "o",
            color="#D55E00",
            ms=9,
            mfc="none",
            mew=2.0,
        )
    except ValueError:
        pass
    ax.set_xlabel("Gain g")
    ax.set_ylabel("Depth D")
    ax.set_title(
        f"(c) Minimum fit loss, $\\varphi$={winner['activation']}"
    )
    fig.colorbar(image, ax=ax, fraction=0.035, pad=0.025, label="Loss")

    ax = fig.add_subplot(gs_fit[0, 1])
    loss_by_activation = min_loss_by_activation(score_rows)
    activations = list(loss_by_activation)
    activation_losses = [loss_by_activation[name] for name in activations]
    bar_colors = [
        "#D55E00" if name == winner["activation"] else "#56B4E9"
        for name in activations
    ]
    ax.bar(
        range(len(activations)),
        activation_losses,
        color=bar_colors,
        edgecolor="0.3",
        lw=0.6,
    )
    ax.set_xticks(range(len(activations)), activations)
    ax.set_ylabel("Minimum fit loss")
    ax.set_title("(d) Best fit by nonlinearity")
    sns.despine(ax=ax)

    # Across-condition data/model summaries.
    gs_metrics = outer[2].subgridspec(1, 4, wspace=0.36)
    ax_rho = fig.add_subplot(gs_metrics[0, 0])
    for L in lengths:
        data_rho = np.asarray(stats[L].rho, dtype=float)
        data_delta = np.asarray(stats[L].delta_m, dtype=float)
        model = model_by_L[L]
        model_rho = np.asarray(model["rho"], dtype=float)
        model_delta = np.asarray(model["delta_m"], dtype=float)
        if data_rho.size and abs(data_rho[0]) > 1e-12:
            data_rho = data_rho / data_rho[0]
        if model_rho.size and abs(model_rho[0]) > 1e-12:
            model_rho = model_rho / model_rho[0]
        ax_rho.plot(
            data_delta, data_rho, color=colors[L], lw=1.8, label=f"{L} m"
        )
        ax_rho.plot(
            model_delta, model_rho, color=colors[L], lw=1.6, ls="--"
        )
    ax_rho.axhline(0.5, color="0.7", ls=":", lw=1)
    ax_rho.set_ylim(-0.05, 1.05)
    ax_rho.set_xlabel(r"Spatial lag $\Delta x$ (m)")
    ax_rho.set_ylabel(r"$\rho(\Delta x)/\rho(0)$")
    ax_rho.set_title("(e) Correlation: data / model")
    ax_rho.legend(
        frameon=False,
        fontsize=7,
        title="solid data; dashed model",
        title_fontsize=7,
    )
    sns.despine(ax=ax_rho)

    x = np.asarray(lengths, dtype=float)
    summary_specs = (
        (
            "half_width_m",
            lambda L: float(stats[L].half_width_m),
            lambda L: float(model_by_L[L]["half_width_m"][0]),
            "Half-width (m)",
            "(f) Correlation half-width",
        ),
        (
            "n_fields",
            lambda L: float(np.nanmean(stats[L].n_fields)),
            lambda L: float(np.nanmean(model_by_L[L]["n_fields"])),
            "Mean # fields",
            "(g) Fields per unit",
        ),
        (
            "widths",
            lambda L: float(np.nanmean(stats[L].widths)),
            lambda L: float(np.nanmean(model_by_L[L]["widths"])),
            "Mean field width (m)",
            "(h) Field width",
        ),
    )
    for col, (_, data_fn, model_fn, ylabel, title) in enumerate(
        summary_specs, start=1
    ):
        ax = fig.add_subplot(gs_metrics[0, col])
        ax.plot(
            x,
            [data_fn(L) for L in lengths],
            "o-",
            color=DATASET_PALETTE[dataset]["data"],
            lw=1.9,
            label="data",
        )
        ax.plot(
            x,
            [model_fn(L) for L in lengths],
            "s--",
            color=DATASET_PALETTE[dataset]["model"],
            lw=1.8,
            mfc="white",
            mew=1.1,
            label="model",
        )
        ax.set_xticks(x, [f"{L}" for L in lengths])
        ax.set_xlabel("Environment length (m)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        if col == 1:
            ax.legend(frameon=False, fontsize=7)
        sns.despine(ax=ax)

    # All five Fig. 2i-m distributions, overlaid across data conditions.
    gs_hist = outer[3].subgridspec(1, 5, wspace=0.34)
    hist_axes = [fig.add_subplot(gs_hist[0, i]) for i in range(5)]
    max_nf = max(
        8,
        2 + max(
            int(np.nanmax(stats[L].n_fields))
            for L in lengths
            if stats[L].n_fields.size
        ),
    )
    width_max = _finite_percentile(
        [stats[L].widths for L in lengths], 97, 1.0
    )
    gap_max = _finite_percentile(
        [stats[L].gaps for L in lengths], 97, 1.0
    )
    logs = [
        np.asarray(stats[L].log_activity, dtype=float)
        for L in lengths
        if stats[L].log_activity.size
    ]
    log_all = np.concatenate(logs) if logs else np.array([-2.0, 2.0])
    log_all = log_all[np.isfinite(log_all)]
    log_lo = max(-4.0, float(np.percentile(log_all, 2)))
    log_hi = float(np.percentile(log_all, 98))
    if log_hi <= log_lo:
        log_hi = log_lo + 1.0

    _condition_hist(
        hist_axes[0],
        {L: stats[L].coverage for L in lengths},
        np.linspace(0.0, 1.0, 22),
        colors,
        "Coverage",
    )
    _condition_hist(
        hist_axes[1],
        {L: stats[L].n_fields for L in lengths},
        np.arange(-0.5, max_nf + 0.5, 1.0),
        colors,
        "# fields",
    )
    _condition_hist(
        hist_axes[2],
        {L: stats[L].widths for L in lengths},
        np.linspace(0.0, width_max, 28),
        colors,
        "Field width (m)",
    )
    _condition_hist(
        hist_axes[3],
        {L: stats[L].gaps for L in lengths},
        np.linspace(0.0, gap_max, 28),
        colors,
        "Gap width (m)",
    )
    _condition_hist(
        hist_axes[4],
        {L: stats[L].log_activity for L in lengths},
        np.linspace(log_lo, log_hi, 36),
        colors,
        r"$\log_{10}$ firing rate",
    )
    for ax, title in zip(
        hist_axes,
        (
            "(i) Coverage",
            "(j) Fields per unit",
            "(k) Field width",
            "(l) Gap width",
            "(m) Log firing rate",
        ),
    ):
        ax.set_title(title)
    hist_axes[0].legend(frameon=False, fontsize=7)

    fig.suptitle(
        f"{meta['label']}: data conditions and fitted random-expansion model",
        fontsize=12,
        y=0.995,
    )
    save_fig(
        fig,
        figs_dir(),
        f"{meta['fig_prefix']}_supplementary_conditions",
    )
    plt.close(fig)


def plot_main_overlay(
    rows: list[dict[str, Any]],
    *,
    name: str = "paper_fig2im_data_vs_model",
    title: str = (
        "Longest environments: data vs winning random-expansion model "
        "(fields = contiguous bins > 20% of map max)"
    ),
    log_xlabel: str = r"per-map robust $z$",
    log_title: str = "(m) In-field log-rate shape",
    log_xlim: tuple[float, float] | None = (-3.0, 3.0),
) -> None:
    """2x2 place-field examples above 2x5 Fig. 2i-m data vs model histograms.

    ``rows`` entries are dicts with keys:
      dataset, label, length, data, model, data_maps, model_maps,
      data_idx, model_idx, data_color, model_color
    """
    fig = plt.figure(figsize=(14.5, 10.2))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.05, 1.55], hspace=0.28)
    gs_ex = outer[0].subgridspec(2, 2, hspace=0.38, wspace=0.22)
    gs_st = outer[1].subgridspec(2, 5, hspace=0.42, wspace=0.32)

    for r, row in enumerate(rows):
        ax_d = fig.add_subplot(gs_ex[r, 0])
        ax_m = fig.add_subplot(gs_ex[r, 1])
        _plot_stacked_maps(ax_d, row["data_maps"], row["data_idx"], row["data_color"])
        _plot_stacked_maps(ax_m, row["model_maps"], row["model_idx"], row["model_color"])
        short = DATASET_PALETTE[row["dataset"]]["short"]
        L = row["length"]
        ax_d.set_title(f"{short} data, {L} m", fontsize=10, color=row["data_color"])
        ax_m.set_title(f"{short} model, {L} m", fontsize=10, color=row["model_color"])
        ax_d.set_ylabel("Example fields\n(max-normalized)")

        axes = [fig.add_subplot(gs_st[r, c]) for c in range(5)]
        plot_data_model_hist_row(
            axes,
            row["data"],
            row["model"],
            row_label=row["label"],
            data_color=row["data_color"],
            model_color=row["model_color"],
            show_legend=True,
            legend_labels=(f"{short} data", f"{short} model"),
            log_xlabel=log_xlabel,
            log_title=log_title,
            log_xlim=log_xlim,
        )

    fig.suptitle(title, fontsize=11, y=0.995)
    save_fig(fig, figs_dir(), name)
    plt.close(fig)


def load_all_data(dataset: str, root: str) -> dict[int, RateMaps]:
    if dataset == "rich2014":
        from load_rich2014 import load_all_sessions, maps_by_track_length

        sessions = load_all_sessions(root=root, download=False)
        tunnels = maps_by_track_length(sessions)
    else:
        from load_data import load_all_tunnels

        tunnels = load_all_tunnels(root=root, inspect=False)
    return {int(L): maps for L, maps in tunnels.items()}


def load_longest_data(
    dataset: str, root: str, longest: int
) -> tuple[RateMaps, dict[str, np.ndarray], np.ndarray]:
    tunnels = load_all_data(dataset, root)
    if longest not in tunnels:
        raise KeyError(f"{dataset}: missing length {longest} m in {sorted(tunnels)}")
    maps = tunnels[longest]
    st = analyze_tunnel(maps, r_th=0.2, mode="model", n_examples=N_EXAMPLE_STACK)
    return maps, stats_dict_from_tunnel(st), np.asarray(st.example_idx, dtype=int)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=("rich", "bats", "both"),
        default="both",
    )
    parser.add_argument("--n-neurons", type=int, default=N_MODEL_NEURONS)
    parser.add_argument("--refresh-targets", action="store_true")
    parser.add_argument(
        "--skip-grid",
        action="store_true",
        help="Only regenerate the main data-model overlay figure",
    )
    args = parser.parse_args()

    set_style()
    root = project_root()
    names = []
    if args.dataset in ("rich", "both"):
        names.append("rich2014")
    if args.dataset in ("bats", "both"):
        names.append("ca1_bats")

    main_rows: list[dict[str, Any]] = []
    order = [n for n in ("ca1_bats", "rich2014") if n in names]
    cached_models: dict[str, dict[int, dict[str, np.ndarray]]] = {}
    cached_model_maps: dict[str, dict[int, RateMaps]] = {}
    cached_data_maps: dict[str, dict[int, RateMaps]] = {}
    cached_data_stats: dict[str, dict[int, Any]] = {}

    for dataset in names:
        meta = WINNERS[dataset]
        print(f"\n=== {meta['label']} ===")
        targets = load_or_build_targets(dataset, root, refresh=args.refresh_targets)
        only = (int(meta["longest"]),) if args.skip_grid else None
        model_by_L, maps_by_L = sample_model_at_lengths(
            meta,
            targets,
            n_neurons=args.n_neurons,
            seed=17 if dataset == "rich2014" else 23,
            keep_maps_for=meta["longest"],
            only_lengths=only,
        )
        cached_models[dataset] = model_by_L
        cached_model_maps[dataset] = maps_by_L
        tunnels = load_all_data(dataset, root)
        stats = {
            int(L): analyze_tunnel(
                maps, r_th=0.2, mode="model", n_examples=N_EXAMPLE_STACK
            )
            for L, maps in tunnels.items()
        }
        cached_data_maps[dataset] = tunnels
        cached_data_stats[dataset] = stats
        if not args.skip_grid:
            rows = load_scores(dataset)
            print(f"  loaded {len(rows)} scored configs")
            plot_grid_search_figure(dataset, rows, targets, model_by_L)
            plot_supplementary_conditions(
                dataset, tunnels, stats, model_by_L, rows
            )

    for dataset in order:
        meta = WINNERS[dataset]
        L = meta["longest"]
        palette = DATASET_PALETTE[dataset]
        print(f"\nLongest-env overlay prep: {meta['label']} ({L} m)")
        data_maps = cached_data_maps[dataset][L]
        data_st = cached_data_stats[dataset][L]
        data = stats_dict_from_tunnel(data_st)
        data_idx = np.asarray(data_st.example_idx, dtype=int)
        model_by_L = cached_models[dataset]
        if L not in model_by_L or L not in cached_model_maps[dataset]:
            raise RuntimeError(f"No model sample/maps for {dataset} {L} m")
        model_maps = cached_model_maps[dataset][L]
        fs = collect_field_stats(model_maps, r_th=0.2, mode="model", min_bins=2)
        model = {
            "coverage": fs["coverage"],
            "n_fields": fs["n_fields"],
            "widths": fs["widths"],
            "gaps": fs["gaps"],
            "log_activity": log_field_shape(model_maps),
            "bin_m": np.array([float(model_maps.bin_m)], dtype=float),
        }
        data = dict(data)
        data["log_activity"] = log_field_shape(data_maps)
        model_idx = pick_overlay_examples(fs, N_EXAMPLE_STACK)
        if len(model_idx) < N_EXAMPLE_STACK:
            model_idx = list(choose_example_indices(model_maps, fs, n=N_EXAMPLE_STACK))
        main_rows.append(
            {
                "dataset": dataset,
                "label": f"{meta['label']}\n{L} m",
                "length": L,
                "data": data,
                "model": model,
                "data_maps": data_maps,
                "model_maps": model_maps,
                "data_idx": data_idx,
                "model_idx": np.asarray(model_idx[:N_EXAMPLE_STACK], dtype=int),
                "data_color": palette["data"],
                "model_color": palette["model"],
            }
        )

    if main_rows:
        plot_main_overlay(main_rows)
        plot_main_overlay(
            main_rows,
            name="paper_fig2im_data_vs_model_lograte_zscore",
            title=(
                "Longest environments: data vs model "
                "(panel m: in-field log rate, robust z-score within each map)"
            ),
        )

    print("\nDone.")


if __name__ == "__main__":
    main()

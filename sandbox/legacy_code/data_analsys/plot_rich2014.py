"""Plot Rich et al. 2014 CA1 maps (CRCNS hc-31) like manuscript Figs. 2e and 3c–h.

Also reproduces the hello-world tutorials:
  - directional rate maps across RUN1 subepochs
  - spike raster + XY + linearized position

Run from the project root:
    python code/data_analsys/plot_rich2014.py
    python code/data_analsys/plot_rich2014.py --session 4
"""

from __future__ import annotations

import argparse
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from analysis import analyze_tunnel, detect_fields_model
from load_data import RateMaps
from load_rich2014 import (
    EPOCH_LABELS,
    NOMINAL_LENGTHS_M,
    SUBEPOCH_LABELS,
    RichSession,
    load_all_sessions,
    maps_by_track_length,
    speed_cm_s,
    to_meters,
)
from paper_plots import (
    plot_fig2e as plot_paper_fig2e,
    plot_fig2im as plot_paper_fig2im,
    plot_fig3 as plot_paper_fig3,
    print_summary,
    set_style as set_paper_style,
)

ENV1_COLOR = "0.15"
ENV2_COLOR = "#E69F00"
FIELD_THRESHOLD = 0.2
SPEED_CM_S = 5.0
LENGTH_ORDER = NOMINAL_LENGTHS_M


def out_dir() -> str:
    folder = os.path.join(HERE, "figs")
    os.makedirs(folder, exist_ok=True)
    return folder


def set_style() -> None:
    set_paper_style()


def save_fig(fig: plt.Figure, name: str) -> None:
    folder = out_dir()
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
    """Replace occupancy NaNs with 0 so matplotlib does not break the line."""
    y = np.asarray(r, dtype=float).copy()
    y[~np.isfinite(y)] = 0.0
    return y


def _select_example_cells(maps: RateMaps, n: int = 4) -> list[tuple[object, dict[int, np.ndarray]]]:
    scored = []
    for cell, dirs in maps.by_cell().items():
        score = 0.0
        for r in dirs.values():
            fld = detect_fields_model(r, maps.x, r_th=FIELD_THRESHOLD)
            score += fld.n_fields * np.log10(max(fld.peak_hz, 1e-3))
        scored.append((score, cell, dirs))
    scored.sort(key=lambda t: t[0], reverse=True)
    return [(cell, dirs) for _, cell, dirs in scored[:n]]

def plot_hello_place_fields(session: RichSession, n_neurons: int = 5) -> None:
    """Directional rate maps for the first pyramidal cells (hello-world PDF)."""
    valid = np.flatnonzero(session.valid)
    cells = valid[:n_neurons]
    n_sub = min(5, len(session.rates_by_subep))
    for local_i, cell in enumerate(cells):
        fig, axs = plt.subplots(n_sub, 1, figsize=(10, 8), squeeze=False)
        axs = axs[:, 0]
        cid = f"{session.animal}_{int(cell)}"
        for subep, ax in enumerate(axs):
            maps = session.rates_by_subep[subep]
            rows = np.flatnonzero(maps.cell_id == cid)
            plotted = False
            for row, color, label in zip(rows, ("#0072B2", "#009E73"), ("Fwd", "Bkwd")):
                ax.plot(maps.x, _for_plot(maps.rates[row]), color=color, lw=1.2, label=label if subep == 0 else None)
                plotted = True
            ax.set_ylabel("r (Hz)")
            ax.set_title(SUBEPOCH_LABELS[subep] if subep < len(SUBEPOCH_LABELS) else f"subepoch {subep}", loc="left", fontsize=9)
            _despine(ax)
        axs[0].legend(frameon=False, loc="upper right")
        axs[0].set_title(f"{session.animal} neuron {int(cell)}")
        axs[-1].set_xlabel("Position (m)")
        fig.tight_layout()
        save_fig(fig, f"science_hello_place_fields_{session.animal}_cell{int(cell)}")
        plt.close(fig)


def plot_hello_spikes_positions(session: RichSession, runs=(1, 2, 3)) -> None:
    """Spike raster + XY + linearized position (hello-world PDF)."""
    valid = np.flatnonzero(session.valid)
    for run in runs:
        epoch = run
        if epoch >= session.timestamps.shape[1]:
            continue
        fig, axs = plt.subplots(3, 1, figsize=(12, 7), sharex=True, tight_layout=True)
        for k, cell in enumerate(valid):
            t_spks = np.asarray(session.timestamps[cell, epoch], dtype=float) / 1e6 / 60.0
            if t_spks.size:
                axs[0].scatter(t_spks, np.repeat(k, t_spks.size), marker="|", c="k", lw=0.4, s=12)
        pos = session.pos_maze[run - 1]
        t_pos = pos[:, 0] / 1e6 / 60.0
        axs[1].plot(t_pos, pos[:, 1], c="#0072B2", lw=0.8, label="x")
        axs[1].plot(t_pos, pos[:, 2], c="#009E73", lw=0.8, label="y")
        if run in (1, 2) and (run - 1) < len(session.pos_lin):
            lin = session.pos_lin[run - 1]
            t_lin = lin[:, 0] / 1e6 / 60.0
            axs[2].plot(t_lin, to_meters(lin[:, 1], session.units_per_cm), c="#0072B2", lw=0.8)
        axs[0].set_title(f"Session {session.index} {session.animal}, {EPOCH_LABELS[epoch]}")
        axs[0].set_ylabel("Neuron")
        axs[1].set_ylabel("X, Y (a.u.)")
        axs[1].legend(frameon=False, loc="upper right")
        axs[2].set_ylabel("Lin. position (m)")
        axs[2].set_xlabel("Time (min)")
        for ax in axs:
            _despine(ax)
        save_fig(fig, f"science_hello_spikes_positions_{session.animal}_{EPOCH_LABELS[epoch].lower()}")
        plt.close(fig)


def plot_paper_fig1_style(session: RichSession, n_cells: int = 3) -> None:
    """Linearized trajectory + spikes and rate map, similar to Science Fig. 1."""
    maps = session.rates_by_subep[3]
    examples = _select_example_cells(maps, n=n_cells)
    lin = session.pos_lin[0]
    t = lin[:, 0]
    x_m = to_meters(lin[:, 1], session.units_per_cm)
    speed = speed_cm_s(lin, session.units_per_cm, session.units_per_second)
    moving = speed > SPEED_CM_S
    x_plot = x_m.copy()
    x_plot[~moving] = np.nan

    fig, axes = plt.subplots(n_cells, 2, figsize=(12.2, 2.4 * n_cells), gridspec_kw={"width_ratios": [1.15, 2.4]})
    if n_cells == 1:
        axes = np.asarray(axes).reshape(1, 2)
    for row, (cell, dirs) in enumerate(examples):
        ax_r, ax_t = axes[row]
        styles = [(ENV1_COLOR, "Fwd"), (ENV2_COLOR, "Bkwd")]
        peak = 0.0
        for d, r in dirs.items():
            peak = max(peak, float(np.nanmax(r)) if np.isfinite(r).any() else 0.0)
            color, label = styles[d] if d < 2 else ("#D55E00", f"dir {d}")
            ax_r.plot(maps.x, _for_plot(r), color=color, lw=1.3, label=label)
        ax_r.set_xlim(maps.x[0], maps.x[-1])
        ax_r.set_ylabel("r (Hz)")
        ax_r.set_title(f"{cell}  peak {peak:.1f} Hz", fontsize=10)
        _despine(ax_r)
        if row == 0:
            ax_r.legend(frameon=False, loc="upper right", fontsize=7)
        if row == n_cells - 1:
            ax_r.set_xlabel("Position (m)")

        ax_t.plot(t / 1e6 / 60.0, x_plot, color="0.75", lw=0.6)
        cell_idx = int(str(cell).rsplit("_", 1)[-1])
        t_spk = np.asarray(session.timestamps[cell_idx, 1], dtype=float)
        if t_spk.size:
            x_spk = np.interp(t_spk, t, x_m)
            spd_spk = np.interp(t_spk, t, speed)
            keep = spd_spk > SPEED_CM_S
            ax_t.scatter(t_spk[keep] / 1e6 / 60.0, x_spk[keep], s=6, c="#D55E00", marker=".", linewidths=0)
        ax_t.set_ylabel("Position (m)")
        _despine(ax_t)
        if row == n_cells - 1:
            ax_t.set_xlabel("Time (min)")
    fig.suptitle(f"{session.animal} RUN1 (Science Fig. 1 analog; speed > {SPEED_CM_S:.0f} cm/s)", fontsize=12)
    fig.tight_layout()
    save_fig(fig, f"science_fig1_style_{session.animal}")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--session', type=int, default=4, help='0-based session for example / hello plots (4-8)')
    parser.add_argument('--no-download', action='store_true')
    parser.add_argument('--skip-hello', action='store_true', help='Skip per-neuron tutorial figures')
    args = parser.parse_args()

    set_style()
    sessions = load_all_sessions(download=not args.no_download)
    if args.session not in sessions:
        raise SystemExit(f'Session {args.session} not loaded. Available: {sorted(sessions)}')
    example = sessions[args.session]

    tunnels = maps_by_track_length(sessions)
    stats = {
        L: analyze_tunnel(maps, r_th=FIELD_THRESHOLD, mode='model', n_examples=4)
        for L, maps in tunnels.items()
    }
    print_summary(stats, label='track')
    figs = os.path.join(HERE, 'figs')
    plot_paper_fig2e(
        tunnels, figs, 'science_fig2e_rich2014_examples',
        'Rich 2014 CA1 examples (Fig. 2e analog). Same neurons across track lengths; forward / backward as two environments.',
        LENGTH_ORDER, env_labels=('Env. 1 / Fwd', 'Env. 2 / Bkwd'), track_cells=True,
    )
    plot_paper_fig2im(
        stats, figs, 'science_fig2im_rich2014_field_stats',
        'Rich 2014 field statistics (Fig. 2i-m analog). Fields: contiguous bins > 20% of map max.',
        LENGTH_ORDER,
    )
    plot_paper_fig3(
        tunnels, stats, figs, 'science_fig3c_h_rich2014',
        'Rich 2014 field scale (Fig. 3 analog). Population rho matches the manuscript kernel analysis.',
        LENGTH_ORDER,
    )
    plot_paper_fig1_style(example)
    if not args.skip_hello:
        plot_hello_place_fields(example, n_neurons=3)
        plot_hello_spikes_positions(example, runs=(1,))
    print('\nDone.')


if __name__ == '__main__':
    main()

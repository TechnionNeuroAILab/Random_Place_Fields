"""Plot Nature 2026 bat CA1 maps like manuscript Figs. 2e, 2i–m, and 3.

Run from the project root or this folder:
    python code/data_analsys/plot_ca1_bats.py
"""

from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from analysis import analyze_tunnel
from load_data import data_dir, load_all_tunnels, project_root
from paper_plots import plot_fig2e, plot_fig2im, plot_fig3, print_summary, set_style

TUNNEL_ORDER = (130, 180, 200)
FIELD_THRESHOLD = 0.2


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="")
    parser.add_argument("--inspect", action="store_true")
    parser.add_argument("--field-mode", choices=("model", "experimental"), default="model")
    args = parser.parse_args()

    set_style()
    root = project_root()
    if args.data_dir:
        candidate = os.path.abspath(args.data_dir)
        if os.path.basename(candidate).lower() == "data":
            root = os.path.dirname(candidate)
        elif os.path.isdir(os.path.join(candidate, "data")):
            root = candidate
        else:
            root = candidate

    print(f"Project root: {root}")
    print(f"Data dir:     {data_dir(root)}")
    tunnels = load_all_tunnels(root=root, inspect=args.inspect)
    stats = {
        L: analyze_tunnel(maps, r_th=FIELD_THRESHOLD, mode=args.field_mode, n_examples=4)
        for L, maps in tunnels.items()
    }
    print_summary(stats, label="tunnel")
    figs = os.path.join(HERE, "figs")
    plot_fig2e(
        tunnels, figs, "nature_fig2e_ca1_examples",
        "CA1 examples (Fig. 2e analog). Two flight directions as two environments; scaled to each direction's max.",
        TUNNEL_ORDER, env_labels=("Env. 1", "Env. 2"), track_cells=False,
    )
    plot_fig2im(
        stats, figs, "nature_fig2im_ca1_field_stats",
        "CA1 field statistics (Fig. 2i–m analog). Fields: contiguous bins > 20% of map max.",
        TUNNEL_ORDER,
    )
    plot_fig3(
        tunnels, stats, figs, "nature_fig3c_h_ca1",
        "CA1 field scale (Fig. 3 analog). Population ρ matches the manuscript kernel analysis.",
        TUNNEL_ORDER,
    )
    print("\nDone.")


if __name__ == "__main__":
    main()

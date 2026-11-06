"""Data targets, parameter grid and loss of the Fig. 3 network fit.

Each dataset (rats: 3-48 m tracks, Rich et al. 2014; bats: 130-200 m tunnels,
Maimon et al. 2026) is summarised, for every track length, by the population
correlation rho(dx), its half-width, and the distributions over cells of the
number of fields, field width and coverage. A model is scored against them with

    loss = MSE of rho(dx)/rho(0) for dx/L in [0, 0.4]
           + squared relative error of the half-correlation width
           + 0.35 W1(# fields) + 0.35 W1(field width / L) + 0.2 W1(coverage)

(W1: Wasserstein-1 distance), averaged over track lengths. The scan itself is in
``network_scan.py``.

The data targets are cached in ``match_out/targets_<dataset>.pkl``; to rebuild
them from the .mat files in ``data/``:

    python code/ca1_analysis/match_params.py --dataset both
"""

from __future__ import annotations

import argparse
import csv
import os
import pickle
import sys
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import wasserstein_distance

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from analysis import collect_field_stats, half_correlation_width, population_correlation_profile
from load_data import RateMaps, load_all_tunnels, project_root

FIELD_THRESHOLD = 0.2
FRAC_GRID = np.linspace(0.0, 0.40, 41)    # lags dx/L at which rho is compared

ARC_SPANS = (0.25 * np.pi, 0.5 * np.pi, 0.75 * np.pi, np.pi)


@dataclass(frozen=True)
class SweepConfig:
    name: str             # tag of the output files
    activations: tuple[str, ...]
    gains: tuple[float, ...]
    layers: tuple[int, ...]
    etas: tuple[float, ...]
    scale_modes: tuple[str, ...]
    r_m: dict             # {dataset: RBF input length scales (m)}
    n_neurons: int = 256  # recorded units per network
    n_bins: int = 160     # spatial bins per track
    n_seeds: int = 2      # networks per track length
    sigma_b: float = 0.10
    beta: float = 5.0


def default_config() -> SweepConfig:
    """The scan of Figs. 3, S2, S3: tanh networks with the RBF input."""
    return SweepConfig(
        name="tanh",
        activations=("tanh",),
        gains=(1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 16.0, 24.0),
        layers=(1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16),
        etas=(0.5, 1.0, 1.5, 2.0, 2.5, 3.0),
        scale_modes=("rbf",),
        r_m={"rich2014": (0.375, 0.75, 1.5, 3.0, 6.0, 12.0, 24.0),
             "ca1_bats": (15.0, 30.0, 60.0, 120.0, 240.0, 480.0, 960.0, 1920.0, 3840.0)},
    )


def nonlinearity_config() -> SweepConfig:
    """The earlier, smaller scan that compares four nonlinearities and two inputs (Figs. S2d, S3d)."""
    return SweepConfig(
        name="finite_all",
        activations=("tanh", "erf", "relu", "softplus"),
        gains=(1.0, 2.0, 3.0, 5.0, 8.0),
        layers=(1, 2, 3, 4, 5, 6, 8, 10),
        etas=(0.5, 1.0, 1.5, 2.0, 2.5),
        scale_modes=("arc", "rbf"),
        r_m={"rich2014": (1.5, 3.0, 6.0, 12.0, 24.0),
             "ca1_bats": (15.0, 30.0, 60.0, 120.0, 240.0)},
    )


def out_dir() -> str:
    folder = os.path.join(HERE, "match_out")
    os.makedirs(folder, exist_ok=True)
    return folder


def targets_path(dataset: str) -> str:
    return os.path.join(out_dir(), f"targets_{dataset}.pkl")


def _finite(v: np.ndarray) -> np.ndarray:
    y = np.asarray(v, dtype=float).ravel()
    return y[np.isfinite(y)]


def _track_x(length_m: float, n_bins: int) -> np.ndarray:
    """Bin centres of a track of length ``length_m``."""
    return (np.arange(n_bins, dtype=float) + 0.5) * (float(length_m) / n_bins)


def rho_on_frac(delta_m: np.ndarray, rho: np.ndarray, length_m: float) -> np.ndarray:
    """rho(dx)/rho(0) interpolated on FRAC_GRID (dx in units of the track length)."""
    x = np.asarray(delta_m, dtype=float) / max(float(length_m), 1e-9)
    y = np.asarray(rho, dtype=float)
    if y.size == 0 or not np.isfinite(y[0]) or abs(y[0]) < 1e-12:
        return np.full(FRAC_GRID.shape, np.nan, dtype=float)
    y = y / y[0]
    order = np.argsort(x)
    return np.interp(FRAC_GRID, x[order], y[order], left=y[order][0], right=np.nan)


def summarize_maps(maps: RateMaps) -> dict[str, np.ndarray]:
    """Field statistics and population correlation of a set of rate maps (data or model)."""
    fs = collect_field_stats(maps, r_th=FIELD_THRESHOLD)
    delta, rho = population_correlation_profile(maps.rates, maps.x)
    return {
        "n_fields": fs["n_fields"],
        "widths": fs["widths"],
        "gaps": fs["gaps"],
        "coverage": fs["coverage"],
        "log_activity": fs["log_activity"],
        "delta_m": delta,
        "rho": rho,
        "half_width_m": np.array([half_correlation_width(delta, rho)], dtype=float),
        "bin_m": np.array([float(maps.bin_m)], dtype=float),
    }


def mean_stats(stats_list: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Combine the statistics of several networks: pool the distributions, average the curves."""
    out: dict[str, np.ndarray] = {}
    for key in ("n_fields", "widths", "gaps", "coverage", "log_activity"):
        parts = [s[key] for s in stats_list if key in s and s[key].size]
        out[key] = np.concatenate(parts) if parts else np.array([], dtype=float)
    for key in ("delta_m", "rho", "half_width_m", "bin_m"):
        parts = [s[key] for s in stats_list if key in s]
        out[key] = np.nanmean(np.stack(parts, axis=0), axis=0) if parts else np.array([], dtype=float)
    return out


def build_targets(dataset: str, root: str) -> dict[str, Any]:
    """Data statistics of every track length of one dataset."""
    if dataset == "rich2014":
        from load_rich2014 import load_all_sessions, maps_by_track_length
        tracks = maps_by_track_length(load_all_sessions(root=root, download=False))
    else:
        tracks = load_all_tunnels(root=root)
    lengths = {}
    for L, maps in sorted(tracks.items()):
        st = summarize_maps(maps)
        lengths[int(L)] = {
            "length_m": float(maps.length_m),
            "n_maps": int(maps.n_maps),
            "n_bins": int(maps.n_bins),
            "n_fields": st["n_fields"],
            "widths": st["widths"],
            "coverage": st["coverage"],
            "delta_m": st["delta_m"],
            "rho": st["rho"],
            "half_width_m": float(st["half_width_m"][0]),
            "rho_frac": rho_on_frac(st["delta_m"], st["rho"], maps.length_m),
        }
    return {"name": dataset, "lengths": lengths}


def load_or_build_targets(dataset: str, root: str, refresh: bool = False) -> dict[str, Any]:
    path = targets_path(dataset)
    if os.path.isfile(path) and not refresh:
        with open(path, "rb") as f:
            return pickle.load(f)
    blob = build_targets(dataset, root)
    with open(path, "wb") as f:
        pickle.dump(blob, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"wrote {path}")
    return blob


def _w1(a: np.ndarray, b: np.ndarray) -> float:
    aa, bb = _finite(a), _finite(b)
    if aa.size == 0 or bb.size == 0:
        return float("nan")
    return float(wasserstein_distance(aa, bb))


def _nanmean(values) -> float:
    y = np.asarray(list(values), dtype=float)
    if y.size == 0 or not np.any(np.isfinite(y)):
        return float("nan")
    return float(np.nanmean(y))


def _mse(a: np.ndarray, b: np.ndarray) -> float:
    mask = np.isfinite(a) & np.isfinite(b)
    if not np.any(mask):
        return float("nan")
    return float(np.mean((a[mask] - b[mask]) ** 2))


def _rel_sq(a: float, b: float) -> float:
    if not np.isfinite(a) or not np.isfinite(b):
        return float("nan")
    return float(((a - b) / (abs(a) + 1e-6)) ** 2)


def score_against_length(model: dict[str, np.ndarray], target: dict[str, Any]) -> dict[str, float]:
    """The five loss terms for one track length, plus a few model summaries for the scan table."""
    length = float(target["length_m"])
    widths_t = _finite(target["widths"]) / max(length, 1e-9)
    widths_m = _finite(model["widths"]) / max(length, 1e-9)
    return {
        "loss_rho": _mse(target["rho_frac"], rho_on_frac(model["delta_m"], model["rho"], length)),
        "loss_hw": _rel_sq(float(target["half_width_m"]), float(model["half_width_m"][0])),
        "loss_nfields": _w1(target["n_fields"], model["n_fields"]),
        "loss_width": _w1(widths_t, widths_m),
        "loss_coverage": _w1(target["coverage"], model["coverage"]),
        "model_half_width_m": float(model["half_width_m"][0]),
        "model_n_fields_mean": float(np.nanmean(model["n_fields"])) if model["n_fields"].size else float("nan"),
        "model_width_med": float(np.nanmedian(widths_m)) if widths_m.size else float("nan"),
        "model_coverage_mean": float(np.nanmean(model["coverage"])) if model["coverage"].size else float("nan"),
    }


def combine_losses(parts: dict[str, float]) -> float:
    """Weighted sum of the loss terms; an undefined term (NaN) is left out."""
    terms = [
        (1.00, parts["loss_rho"]),
        (1.00, parts["loss_hw"]),
        (0.35, parts["loss_nfields"]),
        (0.35, parts["loss_width"]),
        (0.20, parts["loss_coverage"]),
    ]
    vals = [w * v for w, v in terms if np.isfinite(v)]
    return float(sum(vals)) if vals else float("inf")


CSV_FIELDS = [
    "dataset", "activation", "gain", "layer", "eta", "scale_mode", "scale",
    "loss", "loss_max_length", "loss_rho", "loss_hw", "loss_nfields", "loss_width", "loss_coverage",
    "model_half_width_m", "model_n_fields_mean", "model_width_med", "model_coverage_mean",
]


def write_csv(path: str, rows: list[dict[str, Any]]) -> None:
    extra = sorted({k for row in rows for k in row if k not in CSV_FIELDS})
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS + extra, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    p = argparse.ArgumentParser(description="Rebuild the cached data targets from the .mat files.")
    p.add_argument("--dataset", choices=("rich", "bats", "both"), default="both")
    args = p.parse_args()
    names = {"rich": ["rich2014"], "bats": ["ca1_bats"], "both": ["rich2014", "ca1_bats"]}[args.dataset]
    for name in names:
        load_or_build_targets(name, project_root(), refresh=True)


if __name__ == "__main__":
    main()

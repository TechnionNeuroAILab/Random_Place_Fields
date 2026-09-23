"""Match random-expansion parameters (phi, D, g, eta, scale) to CA1 rate-map stats.

For each dataset the script:
  1. Computes the same observables as Figs. 2-3 (rho(dx), half-width, field histograms).
  2. Sweeps hidden-layer nonlinearity, depth, gain, threshold, and input scale.
  3. Scores NNGP/GP samples against those observables.
  4. Reports the degenerate (D, g) family within 15% of the best loss.

Jobs are parallelized over (activation, gain) with max(1, CPU // 6) workers.

    python code/data_analsys/match_params.py
    python code/data_analsys/match_params.py --dataset both
    python code/data_analsys/match_params.py --dataset rich --quick
    python code/data_analsys/match_params.py --dataset bats --n-jobs 2
"""

from __future__ import annotations

import argparse
import csv
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from multiprocessing import freeze_support
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from scipy.stats import wasserstein_distance

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from analysis import (
    collect_field_stats,
    half_correlation_width,
    population_correlation_profile,
)
from load_data import RateMaps, load_all_tunnels, project_root
from model_kernel import (
    covariance_factor,
    input_correlation,
    layer_correlation,
    rate_maps_from_preact,
    rho_lookup_table,
    sample_from_factor,
    sample_preactivations,
    var_sequence,
)

FIELD_THRESHOLD = 0.2
FAMILY_RTOL = 0.15
FRAC_GRID = np.linspace(0.0, 0.40, 41)
BETA_RATE = 5.0
SIGMA_B = 0.10

RICH_R_M = (1.5, 3.0, 6.0, 12.0, 24.0)
BAT_R_M = (15.0, 30.0, 60.0, 120.0, 240.0)
ARC_SPANS = (0.25 * np.pi, 0.5 * np.pi, 0.75 * np.pi, np.pi)


@dataclass(frozen=True)
class SweepConfig:
    activations: tuple[str, ...]
    gains: tuple[float, ...]
    layers: tuple[int, ...]
    etas: tuple[float, ...]
    scale_modes: tuple[str, ...]
    n_neurons: int
    n_bins: int
    n_seeds: int
    n_gh: int
    sigma_b: float = SIGMA_B
    beta: float = BETA_RATE
    family_rtol: float = FAMILY_RTOL


def parallel_job_count(n_cpu: int | None = None) -> int:
    n = int(n_cpu if n_cpu is not None else (os.cpu_count() or 1))
    return max(1, n // 6)


def out_dir() -> str:
    folder = os.path.join(HERE, "match_out")
    os.makedirs(folder, exist_ok=True)
    return folder


def default_config(quick: bool) -> SweepConfig:
    if quick:
        return SweepConfig(
            activations=("tanh", "relu"),
            gains=(2.0, 5.0),
            layers=(1, 4, 8),
            etas=(1.0, 1.5),
            scale_modes=("arc", "rbf"),
            n_neurons=96,
            n_bins=96,
            n_seeds=1,
            n_gh=24,
        )
    return SweepConfig(
        activations=("tanh", "erf", "relu", "softplus"),
        gains=(1.0, 2.0, 3.0, 5.0, 8.0),
        layers=(1, 2, 3, 4, 5, 6, 8, 10),
        etas=(0.5, 1.0, 1.5, 2.0, 2.5),
        scale_modes=("arc", "rbf"),
        n_neurons=256,
        n_bins=160,
        n_seeds=2,
        n_gh=32,
    )


def r_grid_for(dataset: str) -> tuple[float, ...]:
    if dataset == "rich2014":
        return RICH_R_M
    if dataset == "ca1_bats":
        return BAT_R_M
    raise ValueError(dataset)


def _finite(v: np.ndarray) -> np.ndarray:
    y = np.asarray(v, dtype=float).ravel()
    return y[np.isfinite(y)]


def rho_on_frac(delta_m: np.ndarray, rho: np.ndarray, length_m: float) -> np.ndarray:
    x = np.asarray(delta_m, dtype=float) / max(float(length_m), 1e-9)
    y = np.asarray(rho, dtype=float)
    out = np.full(FRAC_GRID.shape, np.nan, dtype=float)
    if y.size == 0 or not np.isfinite(y[0]) or abs(y[0]) < 1e-12:
        return out
    y = y / y[0]
    order = np.argsort(x)
    x, y = x[order], y[order]
    out = np.interp(FRAC_GRID, x, y, left=y[0], right=np.nan)
    return out


def summarize_maps(maps: RateMaps) -> dict[str, np.ndarray]:
    fs = collect_field_stats(maps, r_th=FIELD_THRESHOLD, mode="model")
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


def _target_from_maps(maps: RateMaps) -> dict[str, Any]:
    st = summarize_maps(maps)
    return {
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


def load_rich_targets(root: str) -> dict[str, Any]:
    from load_rich2014 import load_all_sessions, maps_by_track_length

    sessions = load_all_sessions(root=root, download=False)
    tunnels = maps_by_track_length(sessions)
    lengths = {}
    for L, maps in sorted(tunnels.items()):
        lengths[int(L)] = _target_from_maps(maps)
        print(
            f"  rich {L:.0f} m: {maps.n_maps} maps, "
            f"half-width={lengths[int(L)]['half_width_m']:.2f} m"
        )
    return {"name": "rich2014", "lengths": lengths}


def load_bat_targets(root: str) -> dict[str, Any]:
    tunnels = load_all_tunnels(root=root, inspect=False)
    lengths = {}
    for L, maps in sorted(tunnels.items()):
        lengths[int(L)] = _target_from_maps(maps)
        print(
            f"  bats {L:.0f} m: {maps.n_maps} maps, "
            f"half-width={lengths[int(L)]['half_width_m']:.2f} m"
        )
    return {"name": "ca1_bats", "lengths": lengths}


def targets_path(dataset: str) -> str:
    return os.path.join(out_dir(), f"targets_{dataset}.pkl")


def load_or_build_targets(dataset: str, root: str, refresh: bool) -> dict[str, Any]:
    path = targets_path(dataset)
    if os.path.isfile(path) and not refresh:
        with open(path, "rb") as f:
            blob = pickle.load(f)
        print(f"Loaded cached targets: {path}")
        return blob
    print(f"Building {dataset} field / rho statistics...")
    if dataset == "rich2014":
        blob = load_rich_targets(root)
    elif dataset == "ca1_bats":
        blob = load_bat_targets(root)
    else:
        raise ValueError(dataset)
    with open(path, "wb") as f:
        pickle.dump(blob, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"  cached {path}")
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
    length = float(target["length_m"])
    rho_frac_m = rho_on_frac(model["delta_m"], model["rho"], length)
    widths_t = _finite(target["widths"]) / max(length, 1e-9)
    widths_m = _finite(model["widths"]) / max(length, 1e-9)
    return {
        "loss_rho": _mse(target["rho_frac"], rho_frac_m),
        "loss_hw": _rel_sq(
            float(target["half_width_m"]),
            float(model["half_width_m"][0]),
        ),
        "loss_nfields": _w1(target["n_fields"], model["n_fields"]),
        "loss_width": _w1(widths_t, widths_m),
        "loss_coverage": _w1(target["coverage"], model["coverage"]),
        "model_half_width_m": float(model["half_width_m"][0]),
        "model_n_fields_mean": float(np.nanmean(model["n_fields"]))
        if model["n_fields"].size
        else float("nan"),
        "model_width_med": float(np.nanmedian(widths_m)) if widths_m.size else float("nan"),
        "model_coverage_mean": float(np.nanmean(model["coverage"]))
        if model["coverage"].size
        else float("nan"),
    }


def combine_losses(parts: dict[str, float]) -> float:
    terms = [
        (1.00, parts["loss_rho"]),
        (1.00, parts["loss_hw"]),
        (0.35, parts["loss_nfields"]),
        (0.35, parts["loss_width"]),
        (0.20, parts["loss_coverage"]),
    ]
    vals = [w * v for w, v in terms if np.isfinite(v)]
    if not vals:
        return float("inf")
    return float(sum(vals))


def _track_x(length_m: float, n_bins: int) -> np.ndarray:
    return (np.arange(n_bins, dtype=float) + 0.5) * (float(length_m) / n_bins)


def simulate_length(
    x: np.ndarray,
    length_m: float,
    corr: np.ndarray,
    variance: float,
    gain: float,
    eta: float,
    beta: float,
    n_neurons: int,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    pre = sample_preactivations(x, corr, variance, n_neurons, rng)
    maps = rate_maps_from_preact(x, pre, length_m, gain, eta, beta)
    return summarize_maps(maps)


def mean_stats(stats_list: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    keys_cat = ("n_fields", "widths", "gaps", "coverage", "log_activity")
    keys_mean = ("delta_m", "rho", "half_width_m", "bin_m")
    out: dict[str, np.ndarray] = {}
    for key in keys_cat:
        parts = [s[key] for s in stats_list if key in s and s[key].size]
        out[key] = np.concatenate(parts) if parts else np.array([], dtype=float)
    for key in keys_mean:
        parts = [s[key] for s in stats_list if key in s]
        if not parts:
            out[key] = np.array([], dtype=float)
            continue
        stacked = np.stack(parts, axis=0)
        out[key] = np.nanmean(stacked, axis=0)
    return out


def eval_activation_gain(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Worker: all layers / etas / scales for one (activation, gain)."""
    activation = payload["activation"]
    gain = float(payload["gain"])
    cfg: SweepConfig = payload["cfg"]
    with open(payload["targets_path"], "rb") as f:
        targets = pickle.load(f)
    r_grid = tuple(payload["r_grid"])
    rng = np.random.default_rng(payload["seed"])

    lookups = {}
    variances = {}
    for layer in cfg.layers:
        rho0, rho_l = rho_lookup_table(
            layer, gain, cfg.sigma_b, activation, n_gh=cfg.n_gh
        )
        lookups[layer] = (rho0, rho_l)
        variances[layer] = float(
            var_sequence(layer, gain, cfg.sigma_b, activation, n_gh=cfg.n_gh)[-1]
        )

    rows: list[dict[str, Any]] = []
    length_items = sorted(targets["lengths"].items())
    for scale_mode in cfg.scale_modes:
        scales = ARC_SPANS if scale_mode == "arc" else r_grid
        for scale in scales:
            for layer in cfg.layers:
                rho0_grid, rho_l_grid = lookups[layer]
                q = variances[layer]
                if not np.isfinite(q) or q <= 0:
                    continue
                sampled: dict[int, tuple[np.ndarray, list[np.ndarray]]] = {}
                skip_layer = False
                for L, target in length_items:
                    x = _track_x(target["length_m"], cfg.n_bins)
                    dx = np.abs(x[:, None] - x[None, :])
                    rho0 = input_correlation(dx, target["length_m"], scale_mode, float(scale))
                    corr = layer_correlation(rho0, rho0_grid, rho_l_grid)
                    corr = 0.5 * (corr + corr.T)
                    np.fill_diagonal(corr, 1.0)
                    try:
                        factor = covariance_factor(corr, q)
                    except np.linalg.LinAlgError:
                        skip_layer = True
                        break
                    pres = [
                        sample_from_factor(factor, cfg.n_neurons, rng)
                        for _ in range(cfg.n_seeds)
                    ]
                    sampled[int(L)] = (x, pres)
                if skip_layer:
                    continue

                for eta in cfg.etas:
                    per_length = []
                    length_losses = []
                    for L, target in length_items:
                        x, pres = sampled[int(L)]
                        seed_stats = [
                            summarize_maps(
                                rate_maps_from_preact(
                                    x, pre, target["length_m"], gain, float(eta), cfg.beta
                                )
                            )
                            for pre in pres
                        ]
                        model = mean_stats(seed_stats) if len(seed_stats) > 1 else seed_stats[0]
                        parts = score_against_length(model, target)
                        parts["length_m"] = float(target["length_m"])
                        parts["loss"] = combine_losses(parts)
                        per_length.append(parts)
                        length_losses.append(parts["loss"])
                    finite = [v for v in length_losses if np.isfinite(v)]
                    if not finite:
                        continue
                    row = {
                        "dataset": targets["name"],
                        "activation": activation,
                        "gain": gain,
                        "layer": int(layer),
                        "eta": float(eta),
                        "scale_mode": scale_mode,
                        "scale": float(scale),
                        "loss": float(np.mean(finite)),
                        "loss_max_length": float(np.max(finite)),
                    }
                    keys = (
                        "loss_rho",
                        "loss_hw",
                        "loss_nfields",
                        "loss_width",
                        "loss_coverage",
                        "model_half_width_m",
                        "model_n_fields_mean",
                        "model_width_med",
                        "model_coverage_mean",
                    )
                    for key in keys:
                        row[key] = _nanmean(p[key] for p in per_length)
                    for p in per_length:
                        Lkey = int(round(p["length_m"]))
                        row[f"loss_{Lkey}m"] = p["loss"]
                        row[f"hw_{Lkey}m"] = p["model_half_width_m"]
                    rows.append(row)
    return rows


CSV_FIELDS = [
    "dataset",
    "activation",
    "gain",
    "layer",
    "eta",
    "scale_mode",
    "scale",
    "loss",
    "loss_max_length",
    "loss_rho",
    "loss_hw",
    "loss_nfields",
    "loss_width",
    "loss_coverage",
    "model_half_width_m",
    "model_n_fields_mean",
    "model_width_med",
    "model_coverage_mean",
]


def write_csv(path: str, rows: list[dict[str, Any]]) -> None:
    extra = []
    for row in rows:
        for k in row:
            if k not in CSV_FIELDS and k not in extra:
                extra.append(k)
    fields = CSV_FIELDS + sorted(extra)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def family_rows(rows: list[dict[str, Any]], rtol: float) -> list[dict[str, Any]]:
    finite = [r for r in rows if np.isfinite(r.get("loss", np.nan))]
    if not finite:
        return []
    best = min(r["loss"] for r in finite)
    return [r for r in finite if r["loss"] <= best * (1.0 + rtol)]


def _dg_pairs(rows: list[dict[str, Any]]) -> list[tuple[str, int, float]]:
    seen = []
    for r in sorted(rows, key=lambda z: z["loss"]):
        key = (r["activation"], int(r["layer"]), float(r["gain"]))
        if key not in seen:
            seen.append(key)
    return seen


def print_report(dataset: str, rows: list[dict[str, Any]], rtol: float) -> None:
    finite = [r for r in rows if np.isfinite(r.get("loss", np.nan))]
    print("\n" + "=" * 72)
    print(f"{dataset}: {len(finite)} scored configs")
    if not finite:
        print("  no finite scores")
        return
    finite.sort(key=lambda r: r["loss"])
    print(
        f"{'rank':>4} {'phi':>10} {'D':>3} {'g':>5} {'eta':>5} {'mode':>4} "
        f"{'scale':>8} {'loss':>8}"
    )
    for i, r in enumerate(finite[:12], start=1):
        print(
            f"{i:4d} {r['activation']:>10} {int(r['layer']):3d} {r['gain']:5.1f} "
            f"{r['eta']:5.1f} {r['scale_mode']:>4} {r['scale']:8.3g} {r['loss']:8.4f}"
        )
    fam = family_rows(finite, rtol)
    print(
        f"\nDegenerate family (loss <= {1.0 + rtol:.2f} x best, n={len(fam)}):"
    )
    pairs = _dg_pairs(fam)
    for act, layer, gain in pairs:
        subset = [
            r for r in fam
            if r["activation"] == act and int(r["layer"]) == layer and r["gain"] == gain
        ]
        best = min(subset, key=lambda r: r["loss"])
        print(
            f"  phi={act:8s}  D={layer:2d}  g={gain:4.1f}  "
            f"best loss={best['loss']:.4f}  eta={best['eta']:.1f}  "
            f"{best['scale_mode']} scale={best['scale']:.3g}"
        )
    acts = sorted({p[0] for p in pairs})
    layers = sorted({p[1] for p in pairs})
    gains = sorted({p[2] for p in pairs})
    print(f"  activations in family: {acts}")
    print(f"  layers in family:      {layers}")
    print(f"  gains in family:       {gains}")


def plot_heatmaps(dataset: str, rows: list[dict[str, Any]], cfg: SweepConfig) -> None:
    acts = [a for a in cfg.activations if any(r["activation"] == a for r in rows)]
    if not acts:
        return
    n = len(acts)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 3.6), squeeze=False)
    gains = list(cfg.gains)
    layers = list(cfg.layers)
    for ax, act in zip(axes[0], acts):
        mat = np.full((len(layers), len(gains)), np.nan)
        for i, d in enumerate(layers):
            for j, g in enumerate(gains):
                vals = [
                    r["loss"]
                    for r in rows
                    if r["activation"] == act
                    and int(r["layer"]) == d
                    and r["gain"] == g
                    and np.isfinite(r.get("loss", np.nan))
                ]
                if vals:
                    mat[i, j] = min(vals)
        im = ax.imshow(mat, origin="lower", aspect="auto", cmap="viridis_r")
        ax.set_xticks(range(len(gains)), [f"{g:g}" for g in gains])
        ax.set_yticks(range(len(layers)), [str(d) for d in layers])
        ax.set_xlabel("gain g")
        ax.set_ylabel("layer D")
        ax.set_title(act)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(f"{dataset}: min loss over η and scale", fontsize=12)
    fig.tight_layout()
    stem = os.path.join(out_dir(), f"{dataset}_loss_heatmap")
    fig.savefig(stem + ".pdf")
    fig.savefig(stem + ".png", dpi=160)
    plt.close(fig)
    print(f"  saved {stem}.pdf")


def plot_best_rho(
    dataset: str,
    best: dict[str, Any],
    targets: dict[str, Any],
    cfg: SweepConfig,
) -> None:
    activation = best["activation"]
    gain = float(best["gain"])
    layer = int(best["layer"])
    eta = float(best["eta"])
    mode = best["scale_mode"]
    scale = float(best["scale"])
    rho0, rho_l = rho_lookup_table(layer, gain, cfg.sigma_b, activation, n_gh=cfg.n_gh)
    q = float(var_sequence(layer, gain, cfg.sigma_b, activation, n_gh=cfg.n_gh)[-1])
    rng = np.random.default_rng(0)
    lengths = sorted(targets["lengths"])
    fig, axes = plt.subplots(1, len(lengths), figsize=(4.0 * len(lengths), 3.3), squeeze=False)
    for ax, L in zip(axes[0], lengths):
        target = targets["lengths"][L]
        x = _track_x(target["length_m"], cfg.n_bins)
        dx = np.abs(x[:, None] - x[None, :])
        rho0_mat = input_correlation(dx, target["length_m"], mode, scale)
        corr = layer_correlation(rho0_mat, rho0, rho_l)
        corr = 0.5 * (corr + corr.T)
        np.fill_diagonal(corr, 1.0)
        model = simulate_length(
            x, target["length_m"], corr, q, gain, eta, cfg.beta, cfg.n_neurons, rng
        )
        ax.plot(
            target["delta_m"],
            np.asarray(target["rho"]) / max(float(target["rho"][0]), 1e-12),
            color="0.25",
            lw=2.0,
            label="data",
        )
        ax.plot(
            model["delta_m"],
            np.asarray(model["rho"]) / max(float(model["rho"][0]), 1e-12),
            color="#0072B2",
            lw=2.0,
            label="model",
        )
        ax.set_xlim(0, min(0.4 * target["length_m"], target["delta_m"][-1]))
        ax.set_ylim(-0.2, 1.05)
        ax.set_xlabel(r"$\Delta x$ (m)")
        ax.set_title(f"{L} m")
        ax.grid(True, alpha=0.25, lw=0.5)
        sns.despine(ax=ax)
    axes[0, 0].set_ylabel(r"$\rho(\Delta x)\,/\,\rho(0)$")
    axes[0, 0].legend(frameon=False)
    fig.suptitle(
        f"{dataset} best: φ={activation}, D={layer}, g={gain:g}, η={eta:g}, "
        f"{mode}={scale:g}",
        fontsize=11,
    )
    fig.tight_layout()
    stem = os.path.join(out_dir(), f"{dataset}_best_rho")
    fig.savefig(stem + ".pdf")
    fig.savefig(stem + ".png", dpi=160)
    plt.close(fig)
    print(f"  saved {stem}.pdf")


def set_style() -> None:
    sns.set_style("white")
    plt.rcParams.update({
        "font.size": 10,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
    })


def run_dataset(
    dataset: str,
    cfg: SweepConfig,
    root: str,
    n_jobs: int,
    refresh_targets: bool,
) -> list[dict[str, Any]]:
    targets = load_or_build_targets(dataset, root, refresh=refresh_targets)
    tpath = targets_path(dataset)
    work = []
    seed0 = 17
    for i, act in enumerate(cfg.activations):
        for j, gain in enumerate(cfg.gains):
            work.append(
                {
                    "activation": act,
                    "gain": float(gain),
                    "cfg": cfg,
                    "targets_path": tpath,
                    "r_grid": r_grid_for(dataset),
                    "seed": seed0 + 100 * i + j,
                }
            )
    print(
        f"\nSweep {dataset}: {len(work)} jobs "
        f"({len(cfg.activations)} phi x {len(cfg.gains)} g), "
        f"{n_jobs} workers (CPU/6)"
    )
    rows: list[dict[str, Any]] = []
    if n_jobs == 1 or len(work) == 1:
        for k, payload in enumerate(work, start=1):
            part = eval_activation_gain(payload)
            rows.extend(part)
            print(f"  {k}/{len(work)} {payload['activation']} g={payload['gain']:g} -> {len(part)} configs")
    else:
        with ProcessPoolExecutor(max_workers=n_jobs) as pool:
            futs = {pool.submit(eval_activation_gain, p): p for p in work}
            done = 0
            for fut in as_completed(futs):
                payload = futs[fut]
                done += 1
                try:
                    part = fut.result()
                except Exception as exc:
                    print(
                        f"  FAILED {payload['activation']} g={payload['gain']}: {exc}"
                    )
                    continue
                rows.extend(part)
                print(
                    f"  {done}/{len(work)} {payload['activation']} g={payload['gain']:g} "
                    f"-> {len(part)} configs"
                )

    csv_path = os.path.join(out_dir(), f"{dataset}_scores.csv")
    write_csv(csv_path, rows)
    print(f"  wrote {csv_path}")
    fam = family_rows(rows, cfg.family_rtol)
    fam_path = os.path.join(out_dir(), f"{dataset}_family.csv")
    write_csv(fam_path, fam)
    print_report(dataset, rows, cfg.family_rtol)
    plot_heatmaps(dataset, rows, cfg)
    finite = [r for r in rows if np.isfinite(r.get("loss", np.nan))]
    if finite:
        best = min(finite, key=lambda r: r["loss"])
        plot_best_rho(dataset, best, targets, cfg)
    return rows


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--dataset",
        choices=("rich", "bats", "both"),
        default="both",
        help="rich=Rich 2014 rats, bats=Maimon/Eliav CA1, both=run each",
    )
    p.add_argument("--quick", action="store_true", help="Coarse grid for a smoke test")
    p.add_argument(
        "--n-jobs",
        type=int,
        default=0,
        help="Worker processes (default: CPU // 6)",
    )
    p.add_argument("--refresh-targets", action="store_true", help="Recompute data stats")
    return p.parse_args()


def main() -> None:
    freeze_support()
    args = parse_args()
    set_style()
    root = project_root()
    cfg = default_config(quick=args.quick)
    n_cpu = os.cpu_count() or 1
    n_jobs = args.n_jobs if args.n_jobs > 0 else parallel_job_count(n_cpu)
    names = []
    if args.dataset in ("rich", "both"):
        names.append("rich2014")
    if args.dataset in ("bats", "both"):
        names.append("ca1_bats")
    print(f"Project root: {root}")
    print(f"Output:       {out_dir()}")
    print(
        f"Workers:      {n_jobs}  (cpu={n_cpu}, cpu//6={parallel_job_count(n_cpu)})"
    )
    print(f"Grid:         phi={cfg.activations}  g={cfg.gains}  D={cfg.layers}  eta={cfg.etas}")
    print(f"Scale modes:  {cfg.scale_modes}")
    for name in names:
        run_dataset(name, cfg, root, n_jobs=n_jobs, refresh_targets=args.refresh_targets)
    print("\nDone.")


if __name__ == "__main__":
    main()

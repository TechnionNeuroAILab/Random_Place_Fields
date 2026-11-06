"""Parameter scan of the network model of Figs. 3, S2 and S3.

The model is the random network of Fig. 2 at its actual size: M = 256 input
channels, correlated along the track by an RBF or arc kernel, feed a dense first
layer (weights g N(0,1)/sqrt(M)); then come sparse hidden layers of N = 2000
units (each connection present with probability Q = 0.1, weight
g N(0,1)/sqrt(QN)) with nonlinearity phi. Every unit gets a bias N(0, 0.1^2).
The firing rate of a recorded unit of layer D is the soft threshold of Fig. 2,
r = log(1 + exp(beta (x/g - eta))) / beta, beta = 5.

The grid is ``match_params.default_config``: tanh networks with the RBF input,
11 depths x 8 gains x 6 thresholds x 7 (rats) or 9 (bats) input lengths, 3,696
and 4,752 configurations. ``--nonlinearities`` reruns instead the earlier scan of four
nonlinearities and two inputs (``match_params.nonlinearity_config``, 7,200
configurations), used for Figs. S2d and S3d.

Each configuration is scored on every track length with 2 networks x 256
recorded units on 160 bins, with the loss of ``match_params.py``. One network,
as deep as the deepest layer of the grid, is simulated per (phi, g, input, track,
network) and all depths are read from it. The jobs run in parallel over (phi, g),
job (i, j) with seed 17 + 100 i + j.

    OMP_NUM_THREADS=1 python code/ca1_analysis/network_scan.py --dataset both
    python code/ca1_analysis/network_scan.py --compare    # best configuration of the saved scans

Output: match_out/<dataset>_scores_<scan>.csv, one row per configuration.
"""
from __future__ import annotations

import argparse
import csv
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any

import numpy as np
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from load_data import project_root
from match_params import (
    ARC_SPANS,
    SweepConfig,
    _nanmean,
    _track_x,
    combine_losses,
    default_config,
    load_or_build_targets,
    mean_stats,
    nonlinearity_config,
    out_dir,
    score_against_length,
    summarize_maps,
    targets_path,
    write_csv,
)
from model_kernel import (
    covariance_factor,
    input_correlation,
    phi,
    rate_maps_from_preact,
    sample_from_factor,
)

N_HIDDEN = 2000    # units per hidden layer, as in Fig. 2
Q_CONN = 0.1       # connection probability of the hidden layers
M_INPUT = 256      # input channels


def sparse_weights(n_out: int, n_in: int, gain: float, rng, q: float = Q_CONN) -> sp.csr_matrix:
    """Hidden layer: g*N(0,1)/sqrt(q*n_in), each weight present with probability q."""
    mask = rng.random((n_out, n_in)) < q
    rows, cols = np.nonzero(mask)
    vals = gain * rng.standard_normal(rows.size) / np.sqrt(q * n_in)
    return sp.csr_matrix((vals, (rows, cols)), shape=(n_out, n_in))


def dense_input_weights(n_out: int, gain: float, rng) -> np.ndarray:
    """First layer: dense, g*N(0,1)/sqrt(M)."""
    return gain * rng.standard_normal((n_out, M_INPUT)) / np.sqrt(M_INPUT)


def sample_inputs(rho0: np.ndarray, rng) -> np.ndarray:
    """M input channels along the track (positions x M) with correlation rho0 and variance 1."""
    return sample_from_factor(covariance_factor(rho0, 1.0), M_INPUT, rng)


def project(h: np.ndarray, w, sigma_b: float, rng) -> np.ndarray:
    """Preactivation (positions x units) = h @ w.T + bias."""
    x = np.asarray((w @ h.T).T) if sp.issparse(w) else h @ w.T
    return x + rng.normal(0.0, sigma_b, size=x.shape[1])


def all_layers_finite(rho0, max_layer, gain, activation, cfg, rng) -> dict[int, np.ndarray]:
    """Simulate one network; {layer: preactivations (positions x cfg.n_neurons)} for layers 1..max_layer.

    The same ``cfg.n_neurons`` of the N_HIDDEN units are recorded in every layer.
    """
    u = sample_inputs(rho0, rng)
    x = project(u, dense_input_weights(N_HIDDEN, gain, rng), cfg.sigma_b, rng)
    record = rng.choice(N_HIDDEN, size=cfg.n_neurons, replace=False)
    out = {1: x[:, record]}
    for layer in range(2, max_layer + 1):
        w = sparse_weights(N_HIDDEN, N_HIDDEN, gain, rng)
        x = project(phi(x, activation), w, cfg.sigma_b, rng)
        out[layer] = x[:, record]
    return out


def eval_activation_gain(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Score all depths, thresholds and inputs of one (nonlinearity, gain); one CSV row each."""
    activation, gain = payload["activation"], float(payload["gain"])
    cfg = payload["cfg"]
    with open(payload["targets_path"], "rb") as f:
        targets = pickle.load(f)
    rng = np.random.default_rng(payload["seed"])
    max_layer = max(cfg.layers)

    rows: list[dict[str, Any]] = []
    length_items = sorted(targets["lengths"].items())
    for scale_mode in cfg.scale_modes:
        scales = ARC_SPANS if scale_mode == "arc" else tuple(payload["r_grid"])
        for scale in scales:
            # pre[layer][L] = (positions, [preactivations of each network])
            pre: dict[int, dict[int, tuple[np.ndarray, list[np.ndarray]]]] = {d: {} for d in cfg.layers}
            for L, target in length_items:
                x = _track_x(target["length_m"], cfg.n_bins)
                rho0 = input_correlation(np.abs(x[:, None] - x[None, :]), target["length_m"],
                                         scale_mode, float(scale))
                rho0 = 0.5 * (rho0 + rho0.T)
                nets = [all_layers_finite(rho0, max_layer, gain, activation, cfg, rng)
                        for _ in range(cfg.n_seeds)]
                for d in cfg.layers:
                    pre[d][int(L)] = (x, [net[d] for net in nets])

            # the threshold eta only enters the rate, so the same networks serve all etas
            for layer, by_length in pre.items():
                for eta in cfg.etas:
                    per_length, length_losses = [], []
                    for L, target in length_items:
                        x, pres = by_length[int(L)]
                        stats = [summarize_maps(rate_maps_from_preact(
                            x, p, target["length_m"], gain, float(eta), cfg.beta)) for p in pres]
                        model = mean_stats(stats) if len(stats) > 1 else stats[0]
                        parts = score_against_length(model, target)
                        parts["length_m"] = float(target["length_m"])
                        parts["loss"] = combine_losses(parts)
                        per_length.append(parts)
                        length_losses.append(parts["loss"])
                    finite = [v for v in length_losses if np.isfinite(v)]
                    if not finite:
                        continue
                    row = {
                        "dataset": targets["name"], "variant": cfg.name,
                        "activation": activation, "gain": gain, "layer": int(layer),
                        "eta": float(eta), "scale_mode": scale_mode, "scale": float(scale),
                        "loss": float(np.mean(finite)), "loss_max_length": float(np.max(finite)),
                        # inputs per recorded unit: M for layer 1, Q*N for the sparse layers
                        "last_fan_in": M_INPUT if layer == 1 else int(Q_CONN * N_HIDDEN),
                    }
                    for key in ("loss_rho", "loss_hw", "loss_nfields", "loss_width", "loss_coverage",
                                "model_half_width_m", "model_n_fields_mean", "model_width_med",
                                "model_coverage_mean"):
                        row[key] = _nanmean(p[key] for p in per_length)
                    for p in per_length:
                        row[f"loss_{int(round(p['length_m']))}m"] = p["loss"]
                        row[f"loss_width_{int(round(p['length_m']))}m"] = p["loss_width"]
                    rows.append(row)
    return rows


def scores_path(dataset: str, scan: str = "tanh") -> str:
    return os.path.join(out_dir(), f"{dataset}_scores_{scan}.csv")


def run(dataset: str, n_jobs: int, cfg: SweepConfig) -> list[dict[str, Any]]:
    load_or_build_targets(dataset, project_root())   # builds the data targets if not cached
    work = [
        {"activation": act, "gain": float(g), "cfg": cfg,
         "targets_path": targets_path(dataset), "r_grid": cfg.r_m[dataset],
         "seed": 17 + 100 * i + j}
        for i, act in enumerate(cfg.activations) for j, g in enumerate(cfg.gains)
    ]
    print(f"\n{dataset}: {len(work)} jobs on {n_jobs} workers")
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=n_jobs) as pool:
        futs = {pool.submit(eval_activation_gain, p): p for p in work}
        for k, fut in enumerate(as_completed(futs), start=1):
            p = futs[fut]
            part = fut.result()
            rows.extend(part)
            print(f"  {k}/{len(work)} {p['activation']} g={p['gain']:g}: {len(part)} configurations", flush=True)
    write_csv(scores_path(dataset, cfg.name), rows)
    print(f"  wrote {scores_path(dataset, cfg.name)}")
    return rows


def compare(scan: str) -> None:
    """Print the best configuration of each saved scan and its loss terms."""
    for dataset in ("rich2014", "ca1_bats"):
        path = scores_path(dataset, scan)
        if not os.path.isfile(path):
            print(f"{dataset}: not run ({path} missing)")
            continue
        with open(path, newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r["loss"] not in ("", "inf", "nan")]
        b = min(rows, key=lambda r: float(r["loss"]))
        print(f"{dataset}: {len(rows)} configurations; best loss={float(b['loss']):.4f}  "
              f"phi={b['activation']} D={b['layer']} g={float(b['gain']):g} eta={float(b['eta']):g} "
              f"{b['scale_mode']}={float(b['scale']):g}  "
              f"[rho {float(b['loss_rho']):.3f} hw {float(b['loss_hw']):.3f} "
              f"nf {float(b['loss_nfields']):.3f} w {float(b['loss_width']):.3f} "
              f"cov {float(b['loss_coverage']):.3f}]")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=("rich", "bats", "both"), default="both")
    p.add_argument("--n-jobs", type=int, default=0, help="worker processes (default: min(20, CPUs / 6))")
    p.add_argument("--nonlinearities", action="store_true", help="the earlier scan of four nonlinearities")
    p.add_argument("--compare", action="store_true", help="only print the best configuration of each saved scan")
    args = p.parse_args()
    cfg = nonlinearity_config() if args.nonlinearities else default_config()
    if not args.compare:
        n_jobs = args.n_jobs or min(20, max(1, (os.cpu_count() or 1) // 6))
        names = {"rich": ["rich2014"], "bats": ["ca1_bats"], "both": ["rich2014", "ca1_bats"]}[args.dataset]
        for name in names:
            run(name, n_jobs, cfg)
    compare(cfg.name)


if __name__ == "__main__":
    from multiprocessing import freeze_support

    freeze_support()
    main()

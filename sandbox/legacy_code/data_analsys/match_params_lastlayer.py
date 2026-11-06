"""Exploration: does a Fig. 2-style *finite* last layer improve the Fig. 3 match?

Parallel to ``match_params.py`` (left untouched). Same parameter grid, same data
targets, same loss; only the way the recorded (last) layer is produced changes.

Model variants
--------------
gp           (= match_params.py) The recorded layer-D preactivation is a sample
             of the infinite-width mean-field Gaussian process (NNGP); every
             recorded unit has exactly the same variance q_D.
finite_last  Mean-field GP up to layer D-1, then the last layer is simulated
             exactly as in the Fig. 2 network (code_Rich/nlsh.py): each
             recorded unit sums phi(z) of N=2000 layer-(D-1) units through a
             sparse random matrix (connection prob. Q=0.1, weights
             g*N(0,1)/sqrt(Q*N)). Finite fan-in makes units heterogeneous.
             For D=1 the last layer is Fig. 2's dense input layer
             (weights g*N(0,1)/sqrt(M), M=256 input channels).
finite_all   The whole network is simulated as in Fig. 2 (dense input layer,
             D-1 sparse hidden layers of N=2000 units, nonlinearity phi).
sparse_last  Like finite_last, but the last layer is *sparser* than the rest:
             each recorded unit receives K in {5, 10, 20, 50, 200} inputs
             (K=200 is Fig. 2's Q*N). Few inputs make the recorded units
             heterogeneous (unequal variances), the main feature of the data
             that the homogeneous models miss (broad # fields distribution).

In every variant the firing rate is Fig. 2's soft threshold of the last
preactivation, r = softplus(beta * (x/g - eta)) / beta with beta = 5, and the
input correlation along the track is the same kernel (rbf or arc) as in the
original scan; for the finite variants the inputs are M=256 channels sampled
with that correlation. A small bias (sigma_b = 0.1, as in the GP model) is
kept so that differences come from finite size only.

    python code/data_analsys/match_params_lastlayer.py --variant finite_last
    python code/data_analsys/match_params_lastlayer.py --variant finite_all --dataset rich
    python code/data_analsys/match_params_lastlayer.py --variant sparse_last
    python code/data_analsys/match_params_lastlayer.py --compare   # summary only

Outputs: match_out/<dataset>_scores_<variant>.csv (+ _family_<variant>.csv)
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

from load_data import project_root  # noqa: E402
from match_params import (  # noqa: E402
    ARC_SPANS,
    _nanmean,
    _track_x,
    combine_losses,
    default_config,
    family_rows,
    load_or_build_targets,
    mean_stats,
    out_dir,
    parallel_job_count,
    print_report,
    r_grid_for,
    score_against_length,
    summarize_maps,
    targets_path,
    write_csv,
)
from model_kernel import (  # noqa: E402
    covariance_factor,
    input_correlation,
    layer_correlation,
    phi,
    rate_maps_from_preact,
    rho_lookup_table,
    sample_from_factor,
    var_sequence,
)

# Fig. 2 network (code_Rich/2A_place_fields_1d.ipynb: N=2000, Q=0.1)
N_HIDDEN = 2000
Q_CONN = 0.1
M_INPUT = 256
FAN_INS = (5, 10, 20, 50, 200)   # sparse_last: inputs per recorded unit
VARIANTS = ("finite_last", "finite_all", "sparse_last")


# ── Fig. 2-style random weights ────────────────────────────────────────────
def sparse_weights(n_out: int, n_in: int, gain: float, rng, q: float = Q_CONN) -> sp.csr_matrix:
    """code_Rich/nlsh.make_w: g*N(0,1)/sqrt(q*n_in), kept with probability q."""
    mask = rng.random((n_out, n_in)) < q
    rows, cols = np.nonzero(mask)
    vals = gain * rng.standard_normal(rows.size) / np.sqrt(q * n_in)
    return sp.csr_matrix((vals, (rows, cols)), shape=(n_out, n_in))


def dense_input_weights(n_out: int, gain: float, rng) -> np.ndarray:
    """code_Rich/nlsh.make_nlsh w_in: g*N(0,1)/sqrt(M)."""
    return gain * rng.standard_normal((n_out, M_INPUT)) / np.sqrt(M_INPUT)


def sample_inputs(rho0: np.ndarray, rng) -> np.ndarray:
    """M input channels along the track with correlation rho0 (variance 1)."""
    return sample_from_factor(covariance_factor(rho0, 1.0), M_INPUT, rng)  # (pos, M)


def project(h: np.ndarray, w, sigma_b: float, rng) -> np.ndarray:
    """Preactivation (positions x units) = h @ w.T + bias."""
    x = np.asarray((w @ h.T).T) if sp.issparse(w) else h @ w.T
    return x + rng.normal(0.0, sigma_b, size=x.shape[1])


# ── preactivations of the recorded layer for each variant ─────────────────
def last_layer_finite(rho0, layer, gain, activation, cfg, lookups, variances, rng,
                      fan_in: int | None = None):
    """Mean-field GP up to layer D-1, Fig. 2 finite sparse last layer.

    ``fan_in=None`` is exactly Fig. 2 (dense input layer for D=1, connection
    probability Q=0.1 otherwise); an integer K gives each recorded unit K
    inputs on average (connection probability K / n_inputs).
    """
    if layer == 1:
        u = sample_inputs(rho0, rng)
        if fan_in is None:
            return project(u, dense_input_weights(cfg.n_neurons, gain, rng), cfg.sigma_b, rng)
        w = sparse_weights(cfg.n_neurons, M_INPUT, gain, rng, q=min(1.0, fan_in / M_INPUT))
        return project(u, w, cfg.sigma_b, rng)
    rho0_grid, rho_grid = lookups[layer - 1]
    corr = layer_correlation(rho0, rho0_grid, rho_grid)
    corr = 0.5 * (corr + corr.T)
    np.fill_diagonal(corr, 1.0)
    z_prev = sample_from_factor(covariance_factor(corr, variances[layer - 1]), N_HIDDEN, rng)
    q = Q_CONN if fan_in is None else fan_in / N_HIDDEN
    w = sparse_weights(cfg.n_neurons, N_HIDDEN, gain, rng, q=q)
    return project(phi(z_prev, activation), w, cfg.sigma_b, rng)


def all_layers_finite(rho0, max_layer, gain, activation, cfg, rng) -> dict[int, np.ndarray]:
    """Whole Fig. 2-style network; returns recorded units for every layer."""
    u = sample_inputs(rho0, rng)
    x = project(u, dense_input_weights(N_HIDDEN, gain, rng), cfg.sigma_b, rng)
    record = rng.choice(N_HIDDEN, size=cfg.n_neurons, replace=False)
    out = {1: x[:, record]}
    for layer in range(2, max_layer + 1):
        w = sparse_weights(N_HIDDEN, N_HIDDEN, gain, rng)
        x = project(phi(x, activation), w, cfg.sigma_b, rng)
        out[layer] = x[:, record]
    return out


# ── worker: one (activation, gain) over layers / etas / scales ─────────────
def eval_activation_gain(payload: dict[str, Any]) -> list[dict[str, Any]]:
    activation, gain = payload["activation"], float(payload["gain"])
    cfg, variant = payload["cfg"], payload["variant"]
    with open(payload["targets_path"], "rb") as f:
        targets = pickle.load(f)
    rng = np.random.default_rng(payload["seed"])

    max_layer = max(cfg.layers)
    lookups, variances = {}, {}
    for layer in range(1, max_layer + 1):
        lookups[layer] = rho_lookup_table(layer, gain, cfg.sigma_b, activation, n_gh=cfg.n_gh)
        variances[layer] = float(var_sequence(layer, gain, cfg.sigma_b, activation, n_gh=cfg.n_gh)[-1])

    rows: list[dict[str, Any]] = []
    length_items = sorted(targets["lengths"].items())
    for scale_mode in cfg.scale_modes:
        scales = ARC_SPANS if scale_mode == "arc" else tuple(payload["r_grid"])
        for scale in scales:
            # preactivations of the recorded layer: pre[(layer, K)][L] = (x, [seed arrays])
            fan_ins = FAN_INS if variant == "sparse_last" else (None,)
            pre: dict[tuple, dict[int, tuple[np.ndarray, list[np.ndarray]]]] = {
                (d, k): {} for d in cfg.layers for k in fan_ins
            }
            for L, target in length_items:
                x = _track_x(target["length_m"], cfg.n_bins)
                rho0 = input_correlation(np.abs(x[:, None] - x[None, :]), target["length_m"],
                                         scale_mode, float(scale))
                rho0 = 0.5 * (rho0 + rho0.T)
                if variant == "finite_all":
                    seeds = [all_layers_finite(rho0, max_layer, gain, activation, cfg, rng)
                             for _ in range(cfg.n_seeds)]
                    for d in cfg.layers:
                        pre[(d, None)][int(L)] = (x, [s[d] for s in seeds])
                else:
                    for d in cfg.layers:
                        for k in fan_ins:
                            pre[(d, k)][int(L)] = (x, [
                                last_layer_finite(rho0, d, gain, activation, cfg, lookups,
                                                  variances, rng, fan_in=k)
                                for _ in range(cfg.n_seeds)
                            ])

            for (layer, fan_in), by_length in pre.items():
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
                        "dataset": targets["name"], "variant": variant,
                        "activation": activation, "gain": gain, "layer": int(layer),
                        "eta": float(eta), "scale_mode": scale_mode, "scale": float(scale),
                        "loss": float(np.mean(finite)), "loss_max_length": float(np.max(finite)),
                        "last_fan_in": (fan_in if fan_in is not None
                                        else (M_INPUT if layer == 1 else int(Q_CONN * N_HIDDEN))),
                    }
                    for key in ("loss_rho", "loss_hw", "loss_nfields", "loss_width", "loss_coverage",
                                "model_half_width_m", "model_n_fields_mean", "model_width_med",
                                "model_coverage_mean"):
                        row[key] = _nanmean(p[key] for p in per_length)
                    for p in per_length:
                        row[f"loss_{int(round(p['length_m']))}m"] = p["loss"]
                    rows.append(row)
    return rows


def run(dataset: str, variant: str, n_jobs: int) -> list[dict[str, Any]]:
    cfg = default_config(quick=False)
    targets = load_or_build_targets(dataset, project_root(), refresh=False)
    work = [
        {"activation": act, "gain": float(g), "cfg": cfg, "variant": variant,
         "targets_path": targets_path(dataset), "r_grid": r_grid_for(dataset),
         "seed": 17 + 100 * i + j}
        for i, act in enumerate(cfg.activations) for j, g in enumerate(cfg.gains)
    ]
    print(f"\n{dataset} / {variant}: {len(work)} jobs on {n_jobs} workers")
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=n_jobs) as pool:
        futs = {pool.submit(eval_activation_gain, p): p for p in work}
        for k, fut in enumerate(as_completed(futs), start=1):
            p = futs[fut]
            part = fut.result()
            rows.extend(part)
            print(f"  {k}/{len(work)} {p['activation']} g={p['gain']:g} -> {len(part)} configs", flush=True)
    write_csv(os.path.join(out_dir(), f"{dataset}_scores_{variant}.csv"), rows)
    write_csv(os.path.join(out_dir(), f"{dataset}_family_{variant}.csv"), family_rows(rows, cfg.family_rtol))
    print_report(f"{dataset} [{variant}]", rows, cfg.family_rtol)
    return rows


def _best(path: str) -> dict[str, Any] | None:
    if not os.path.isfile(path):
        return None
    with open(path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["loss"] not in ("", "inf", "nan")]
    return min(rows, key=lambda r: float(r["loss"])) if rows else None


def compare() -> None:
    """Best configuration and loss terms for each variant and dataset."""
    for dataset in ("rich2014", "ca1_bats"):
        print(f"\n{dataset}")
        for variant, fname in (("gp", f"{dataset}_scores.csv"),
                               *((v, f"{dataset}_scores_{v}.csv") for v in VARIANTS)):
            b = _best(os.path.join(out_dir(), fname))
            if b is None:
                print(f"  {variant:12s} (not run)")
                continue
            fan = f" K={b['last_fan_in']}" if b.get("last_fan_in") else ""
            print(f"  {variant:12s} loss={float(b['loss']):.4f}{fan}  phi={b['activation']} D={b['layer']} "
                  f"g={float(b['gain']):g} eta={float(b['eta']):g} {b['scale_mode']}={float(b['scale']):g}  "
                  f"[rho {float(b['loss_rho']):.3f} hw {float(b['loss_hw']):.3f} "
                  f"nf {float(b['loss_nfields']):.3f} w {float(b['loss_width']):.3f} "
                  f"cov {float(b['loss_coverage']):.3f}]")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variant", choices=VARIANTS, default="finite_last")
    p.add_argument("--dataset", choices=("rich", "bats", "both"), default="both")
    p.add_argument("--n-jobs", type=int, default=0)
    p.add_argument("--compare", action="store_true", help="only print the comparison table")
    args = p.parse_args()
    if not args.compare:
        n_jobs = args.n_jobs or min(20, parallel_job_count())
        names = {"rich": ["rich2014"], "bats": ["ca1_bats"], "both": ["rich2014", "ca1_bats"]}[args.dataset]
        for name in names:
            run(name, args.variant, n_jobs)
    compare()


if __name__ == "__main__":
    from multiprocessing import freeze_support

    freeze_support()
    main()

"""
Self-contained theory figure generator for the place-fields paper.

All Fig. 3 panels use the large-fan-in sparse network (Regime A) where NNGP
theory and simulation agree. No nlsh / place-field network in this module.

Usage:
    python code/main_theory.py --target main   # fig_3 only
    python code/main_theory.py --target supp   # fig_s2 .. fig_s6
    python code/main_theory.py --target all [--fast]
"""
from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Optional

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from numpy.polynomial.hermite import hermgauss

# ---------------------------------------------------------------------------
# Paths & style
# ---------------------------------------------------------------------------

_CODE_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_CODE_DIR, ".."))


def _overleaf_dir() -> str:
    # Prefer PAPER_BUILD_THEORY_DIR / PAPER_OVERLEAF_DIR for reproducible builds.
    env = os.environ.get("PAPER_BUILD_THEORY_DIR") or os.environ.get("PAPER_OVERLEAF_DIR")
    if env:
        return env
    return os.path.join(_CODE_DIR, "_build", "theory")


def _figures_dir() -> str:
    env = os.environ.get("PAPER_BUILD_THEORY_DIR") or os.environ.get("PAPER_FIGURES_DIR")
    if env:
        return env
    return os.path.join(_CODE_DIR, "_build", "theory")


FIG3_COLORS = {
    "depth": ("#56B4E9", "#009E73", "#E69F00"),
    "sim": "#0072B2",
    "theory": "#CC79A7",
    "ell": "#0072B2",
    "signal": "#D55E00",
    "rho": "#0072B2",
    "accent": "#666666",
}


@dataclass(frozen=True)
class TheoryNetConfig:
    """Large-fan-in sparse network (Regime A) — theory/sim matched parameters."""
    sigma_w: float = 1.2
    sigma_b: float = 0.10
    K: int = 1024
    width: int = 6000
    d_input: int = 512
    n_theta: int = 100
    depth_max: int = 10
    layers_plot: tuple[int, ...] = (1, 4, 8)
    depth_sweep: tuple[int, ...] = tuple(range(1, 11))
    n_corr_bins: int = 35
    n_gh: int = 40
    # panel (a): arc length for manifold (π/2 = quarter-circle, π = semicircle)
    theta_max: float = np.pi
    # panel (c)
    rho0_validate: float = 0.30
    n_trials_validate: int = 5
    # panel (d)
    tradeoff_depth: int = 8
    tradeoff_rho0: float = 0.9
    tradeoff_n_sigma: int = 40
    # panel (a): manifold ensembles & anchored theory
    n_seeds: int = 5
    anchor_from_layer: int = 1


def set_plot_style() -> None:
    plt.rcParams.update({
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 12,
        "legend.fontsize": 9,
        "figure.dpi": 100,
    })
    sns.set_style("white")


def _despine(ax, twin_ax=None) -> None:
    sns.despine(ax=ax)
    if twin_ax is not None:
        sns.despine(ax=twin_ax, left=True)


def _plot_theory_overlay(
    ax,
    x: np.ndarray,
    y: np.ndarray,
    color: str,
    label: str | None = None,
) -> None:
    """Dashed theory curve drawn on top of simulation with a light halo."""
    (line,) = ax.plot(
        x,
        y,
        linestyle=(0, (5, 2.5)),
        color=color,
        lw=2.8,
        solid_capstyle="round",
        zorder=5,
        label=label,
    )
    line.set_path_effects([
        pe.Stroke(linewidth=5.0, foreground="white", alpha=0.92),
        pe.Normal(),
    ])


def save_publication(stem: str, dpi: int = 200) -> None:
    fig = plt.gcf()
    for directory in (_overleaf_dir(), _figures_dir()):
        os.makedirs(directory, exist_ok=True)
        fig.savefig(os.path.join(directory, f"{stem}.png"), dpi=dpi, bbox_inches="tight")
        fig.savefig(os.path.join(directory, f"{stem}.pdf"), dpi=dpi, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Gauss–Hermite NNGP theory
# ---------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _hermgauss_cached(n_gh: int):
    return hermgauss(n_gh)


def gh_expect_tanh_sq(var: float, n_gh: int = 50) -> float:
    if var <= 0.0:
        return 0.0
    xs, ws = _hermgauss_cached(n_gh)
    U = np.sqrt(2.0 * var) * xs
    return float(np.sum(ws * np.tanh(U) ** 2) / np.sqrt(np.pi))


def gh_expect_tanh_tanh(a: float, b: float, c: float, n_gh: int = 40) -> float:
    if a <= 0.0 or b <= 0.0:
        return 0.0
    rho = float(np.clip(c / np.sqrt(a * b), -1.0, 1.0))
    s = np.sqrt(max(1.0 - rho * rho, 0.0))
    xs, ws = _hermgauss_cached(n_gh)
    X = np.sqrt(2.0) * xs
    xi1 = X[:, None]
    xi2 = X[None, :]
    weight = (ws[:, None] * ws[None, :]) / np.pi
    U = np.sqrt(a) * xi1
    V = np.sqrt(b) * (rho * xi1 + s * xi2)
    return float(np.sum(weight * np.tanh(U) * np.tanh(V)))


def _sigmaxx_sequence(
    depth: int,
    sigma_w: float,
    sigma_b: float,
    q0: float = 1.0,
    n_gh: int = 40,
) -> np.ndarray:
    sig = sigma_w ** 2 * q0 + sigma_b ** 2
    seq = [sig]
    for _ in range(1, depth):
        sig = sigma_w ** 2 * gh_expect_tanh_sq(sig, n_gh=n_gh) + sigma_b ** 2
        seq.append(sig)
    return np.array(seq, dtype=np.float64)


def _rho_propagate_from_layer(
    rho_at_La: np.ndarray,
    anchor_L: int,
    target_L: int,
    sigma_w: float,
    sigma_b: float,
    n_gh: int = 40,
    var_seq: Optional[np.ndarray] = None,
    q0: float = 1.0,
) -> np.ndarray:
    """Propagate a correlation profile from layer anchor_L to target_L."""
    rho_at_La = np.asarray(rho_at_La, dtype=float)
    if anchor_L < 1 or target_L < 1:
        raise ValueError("layer indices must be >= 1")
    if target_L == anchor_L:
        return rho_at_La.copy()
    if target_L < anchor_L:
        raise ValueError("target_L must be >= anchor_L")

    if var_seq is None:
        var_seq = _sigmaxx_sequence(target_L, sigma_w, sigma_b, q0=q0, n_gh=n_gh)
    else:
        var_seq = np.asarray(var_seq, dtype=float)[:target_L]

    out = np.empty_like(rho_at_La, dtype=float)
    for i, rho_a in enumerate(rho_at_La):
        sig_xy = float(rho_a) * var_seq[anchor_L - 1]
        rho = float(rho_a)
        for ell in range(anchor_L, target_L):
            a = var_seq[ell - 1]
            k_xy = gh_expect_tanh_tanh(a, a, sig_xy, n_gh=n_gh)
            sig_xy = sigma_w ** 2 * k_xy + sigma_b ** 2
            rho = sig_xy / var_seq[ell]
        out[i] = rho
    return out


def _rho_propagate_from_layer1(
    rho_at_L1: np.ndarray,
    target_L: int,
    sigma_w: float,
    sigma_b: float,
    n_gh: int = 40,
    var_seq: Optional[np.ndarray] = None,
    q0: float = 1.0,
) -> np.ndarray:
    """Propagate correlation profile from measured layer-1 values to target_L."""
    return _rho_propagate_from_layer(
        rho_at_L1, 1, target_L, sigma_w, sigma_b, n_gh=n_gh, var_seq=var_seq, q0=q0,
    )


def theory_rho_vs_delta_anchored(
    delta_grid: np.ndarray,
    rho_anchor_delta: np.ndarray,
    rho_anchor_values: np.ndarray,
    target_L: int,
    cfg: TheoryNetConfig,
    var_seq: Optional[np.ndarray] = None,
    q0: float = 1.0,
    anchor_L: Optional[int] = None,
) -> np.ndarray:
    """NNGP profile anchored to simulated rho at layer anchor_L (default cfg.anchor_from_layer)."""
    anchor_L = cfg.anchor_from_layer if anchor_L is None else anchor_L
    rho_interp = np.interp(
        delta_grid, rho_anchor_delta, rho_anchor_values,
        left=float(rho_anchor_values[0]), right=float(rho_anchor_values[-1]),
    )
    if target_L == anchor_L:
        return rho_interp
    return _rho_propagate_from_layer(
        rho_interp,
        anchor_L,
        target_L,
        cfg.sigma_w,
        cfg.sigma_b,
        n_gh=cfg.n_gh,
        var_seq=var_seq,
        q0=q0,
    )


def rhoL_from_rho0(
    rho0: float,
    depth: int,
    sigma_w: float,
    sigma_b: float,
    n_gh: int = 40,
) -> float:
    seq = _sigmaxx_sequence(depth, sigma_w, sigma_b, n_gh=n_gh)
    sig_xy = sigma_w ** 2 * rho0 + sigma_b ** 2
    rho = sig_xy / seq[0]
    for ell in range(1, depth):
        a = seq[ell - 1]
        sig_xy = sigma_w ** 2 * gh_expect_tanh_tanh(a, a, sig_xy, n_gh=n_gh) + sigma_b ** 2
        rho = sig_xy / seq[ell]
    return float(rho)


def theory_profile_two_inputs(
    x: np.ndarray,
    y: np.ndarray,
    depth: int,
    sigma_w: float,
    sigma_b: float,
    n_gh: int = 40,
) -> dict:
    qx0 = float(np.mean(x * x))
    qy0 = float(np.mean(y * y))
    r0 = float(np.mean(x * y))
    sig_xx = sigma_w ** 2 * qx0 + sigma_b ** 2
    sig_yy = sigma_w ** 2 * qy0 + sigma_b ** 2
    sig_xy = sigma_w ** 2 * r0 + sigma_b ** 2
    corr = [sig_xy / np.sqrt(sig_xx * sig_yy)]
    sig_xx_list, sig_yy_list, sig_xy_list = [sig_xx], [sig_yy], [sig_xy]
    for _ in range(1, depth):
        k_xx = gh_expect_tanh_sq(sig_xx, n_gh=n_gh)
        k_yy = gh_expect_tanh_sq(sig_yy, n_gh=n_gh)
        k_xy = gh_expect_tanh_tanh(sig_xx, sig_yy, sig_xy, n_gh=n_gh)
        sig_xx = sigma_w ** 2 * k_xx + sigma_b ** 2
        sig_yy = sigma_w ** 2 * k_yy + sigma_b ** 2
        sig_xy = sigma_w ** 2 * k_xy + sigma_b ** 2
        sig_xx_list.append(sig_xx)
        sig_yy_list.append(sig_yy)
        sig_xy_list.append(sig_xy)
        corr.append(sig_xy / np.sqrt(sig_xx * sig_yy))
    return {
        "corr": np.array(corr),
        "Sigma_xx": np.array(sig_xx_list),
        "signal": np.sqrt(np.array(sig_xx_list)),
    }


def theory_rho_vs_delta_theta(
    depth: int,
    sigma_w: float,
    sigma_b: float,
    theta_max: float = np.pi / 2,
    n_theta: int = 200,
    n_gh: int = 40,
    q0: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Theory: input rho_in = cos(Delta theta) propagated through depth L."""
    delta = np.linspace(0.0, theta_max, n_theta)
    rhoL = np.array([
        rhoL_from_rho0(float(np.cos(d)), depth, sigma_w, sigma_b, n_gh=n_gh)
        for d in delta
    ])
    return delta, rhoL


def theory_rho_naive_on_grid(
    delta_grid: np.ndarray,
    target_L: int,
    cfg: TheoryNetConfig,
    q0: float = 1.0,
) -> np.ndarray:
    """Naive closure: rho_in = cos(Delta theta), analytic variances."""
    var_seq = _sigmaxx_sequence(target_L, cfg.sigma_w, cfg.sigma_b, q0=q0, n_gh=cfg.n_gh)
    out = np.empty_like(delta_grid, dtype=float)
    for i, d in enumerate(delta_grid):
        rho0 = float(np.cos(d))
        sig_xy = cfg.sigma_w ** 2 * rho0 + cfg.sigma_b ** 2
        rho = sig_xy / var_seq[0]
        for ell in range(1, target_L):
            a = var_seq[ell - 1]
            sig_xy = cfg.sigma_w ** 2 * gh_expect_tanh_tanh(
                a, a, sig_xy, n_gh=cfg.n_gh,
            ) + cfg.sigma_b ** 2
            rho = sig_xy / var_seq[ell]
        out[i] = rho
    return out


def profile_rmse(rho_sim: np.ndarray, rho_th: np.ndarray) -> float:
    """RMSE between two profiles on a common grid."""
    return float(np.sqrt(np.mean((np.asarray(rho_sim) - np.asarray(rho_th)) ** 2)))


# ---------------------------------------------------------------------------
# Inputs & sparse simulation (Regime A)
# ---------------------------------------------------------------------------

def make_correlated_inputs(
    d: int, rho: float, rng: np.random.Generator, normalize: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    x = rng.normal(size=d)
    eps = rng.normal(size=d)
    y = rho * x + np.sqrt(max(1.0 - rho ** 2, 0.0)) * eps
    if normalize:
        x = x / (np.linalg.norm(x) + 1e-12) * np.sqrt(d)
        y = y / (np.linalg.norm(y) + 1e-12) * np.sqrt(d)
    return x.astype(np.float64), y.astype(np.float64)


def make_arc_manifold_inputs(
    d: int,
    n_theta: int,
    rng: np.random.Generator,
    theta_max: float = np.pi / 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Circular arc in a random 2D subspace of R^d; returns theta, U (n_theta, d)."""
    x = rng.normal(size=d)
    x /= np.linalg.norm(x)
    temp = rng.normal(size=d)
    y = temp - x * (temp @ x)
    y /= np.linalg.norm(y)
    theta = np.linspace(0.0, theta_max, n_theta, endpoint=False)
    U = np.array([np.cos(t) * x + np.sin(t) * y for t in theta], dtype=np.float64)
    return theta, U


def make_quarter_circle_inputs(
    d: int, n_theta: int, rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Quarter-circle arc (theta in [0, pi/2))."""
    return make_arc_manifold_inputs(d, n_theta, rng, theta_max=np.pi / 2)


def _sparse_layer(
    H: np.ndarray,
    width: int,
    K: int,
    sigma_w: float,
    sigma_b: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """One layer: H (n_samples, N_prev) -> Z (n_samples, width) preactivations."""
    n, n_prev = H.shape
    parents = rng.integers(0, n_prev, size=(width, K))
    W = rng.normal(0.0, sigma_w / np.sqrt(K), size=(width, K))
    b = rng.normal(0.0, sigma_b, size=(width,))
    Z = np.empty((n, width), dtype=np.float64)
    for j in range(width):
        Z[:, j] = (H[:, parents[j]] * W[j]).sum(axis=1) + b[j]
    return Z


def simulate_two_inputs(
    x: np.ndarray,
    y: np.ndarray,
    depth: int,
    width: int,
    K: int,
    sigma_w: float,
    sigma_b: float,
    rng: np.random.Generator,
) -> dict:
    """Two-input forward pass (same as Regime A validation)."""
    h_x, h_y = x.copy(), y.copy()
    corr, sig_xx = [], []
    for _ in range(depth):
        n_prev = h_x.shape[0]
        parents = rng.integers(0, n_prev, size=(width, K))
        W = rng.normal(0.0, sigma_w / np.sqrt(K), size=(width, K))
        b = rng.normal(0.0, sigma_b, size=(width,))
        z_x = np.array([(h_x[parents[j]] * W[j]).sum() + b[j] for j in range(width)])
        z_y = np.array([(h_y[parents[j]] * W[j]).sum() + b[j] for j in range(width)])
        sx, sy = float(np.mean(z_x * z_x)), float(np.mean(z_y * z_y))
        sxy = float(np.mean(z_x * z_y))
        corr.append(sxy / np.sqrt(sx * sy))
        sig_xx.append(sx)
        h_x, h_y = np.tanh(z_x), np.tanh(z_y)
    return {"corr": np.array(corr), "Sigma_xx": np.array(sig_xx)}


def _manifold_dmax(theta: np.ndarray) -> float:
    return float(np.max([
        abs(theta[j] - theta[i])
        for i in range(len(theta))
        for j in range(i + 1, len(theta))
    ]))


def simulate_manifold_once(
    theta: np.ndarray,
    U: np.ndarray,
    cfg: TheoryNetConfig,
    rng: np.random.Generator,
    dmax: float,
) -> tuple[dict[int, tuple[np.ndarray, np.ndarray]], np.ndarray]:
    """
    One forward pass: H = U (raw manifold inputs, not tanh(U)).
    Returns rho_by_layer[L] = (delta_bins, mean_rho), var_by_layer.
    """
    H = U.copy()
    widths = [cfg.width] * cfg.depth_max
    rho_by_layer: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    var_by_layer = []

    for ell in range(cfg.depth_max):
        Z = _sparse_layer(H, widths[ell], cfg.K, cfg.sigma_w, cfg.sigma_b, rng)
        var_by_layer.append(float(np.mean(Z ** 2)))
        rho_mat = _population_corr_matrix(Z)
        dp, rp = _pairwise_delta_rho(theta, rho_mat)
        rho_by_layer[ell + 1] = _binned_mean(dp, rp, cfg.n_corr_bins, dmax)
        H = np.tanh(Z)

    return rho_by_layer, np.array(var_by_layer)


def simulate_manifold_multi_seed(
    cfg: TheoryNetConfig,
    rng: np.random.Generator,
) -> dict:
    """
    Multi-seed manifold simulation.
    Returns dict with theta, U, q0, dmax, delta_grid,
    rho_mean/std per L, var_mean across seeds.
    """
    theta, U = make_arc_manifold_inputs(
        cfg.d_input, cfg.n_theta, rng, theta_max=cfg.theta_max,
    )
    dmax = cfg.theta_max
    q0 = float(np.mean(U * U))
    delta_grid = np.linspace(0.0, cfg.theta_max, cfg.n_theta)

    rho_samples: dict[int, list[np.ndarray]] = {L: [] for L in range(1, cfg.depth_max + 1)}
    var_samples = []

    for _ in range(cfg.n_seeds):
        seed_rng = np.random.default_rng(int(rng.integers(0, 2**31)))
        rho_by_L, var_by = simulate_manifold_once(theta, U, cfg, seed_rng, dmax)
        var_samples.append(var_by)
        for L in range(1, cfg.depth_max + 1):
            d_bins, r_bins = rho_by_L[L]
            rho_samples[L].append(_interp_binned_profile(delta_grid, d_bins, r_bins))

    rho_mean = {L: np.mean(rho_samples[L], axis=0) for L in rho_samples}
    rho_std = {L: np.std(rho_samples[L], axis=0) for L in rho_samples}
    var_mean = np.mean(var_samples, axis=0)

    # Binned profiles for plotting (use delta_grid as x)
    rho_mean_bins = {L: (delta_grid, rho_mean[L]) for L in rho_mean}
    rho_std_bins = {L: (delta_grid, rho_std[L]) for L in rho_std}

    return {
        "theta": theta,
        "U": U,
        "q0": q0,
        "dmax": dmax,
        "delta_grid": delta_grid,
        "rho_mean": rho_mean_bins,
        "rho_std": rho_std_bins,
        "var_mean": var_mean,
    }


def run_manifold_validation(
    cfg: TheoryNetConfig,
    rng: np.random.Generator,
) -> dict:
    """
    Manifold simulation plus anchored/naive theory profiles and RMSE metrics.
    """
    base = simulate_manifold_multi_seed(cfg, rng)
    delta_grid = base["delta_grid"]
    q0 = base["q0"]
    var_mean = base["var_mean"]
    anchor_L = cfg.anchor_from_layer
    d_anchor, r_anchor = base["rho_mean"][anchor_L]

    rho_in = _empirical_rho_profile(base["theta"], base["U"], delta_grid, cfg)
    rho_cos = np.cos(delta_grid)

    rho_anchored: dict[int, np.ndarray] = {}
    rho_naive: dict[int, np.ndarray] = {}
    rmse_anchored: dict[int, float] = {}
    rmse_naive: dict[int, float] = {}

    for L in range(1, cfg.depth_max + 1):
        _, r_sim = base["rho_mean"][L]
        rho_anchored[L] = theory_rho_vs_delta_anchored(
            delta_grid, d_anchor, r_anchor, L, cfg,
            var_seq=var_mean[:L], q0=q0, anchor_L=anchor_L,
        )
        rho_naive[L] = theory_rho_naive_on_grid(delta_grid, L, cfg, q0=q0)
        rmse_anchored[L] = profile_rmse(r_sim, rho_anchored[L])
        rmse_naive[L] = profile_rmse(r_sim, rho_naive[L])

    return {
        **base,
        "rho_in": rho_in,
        "rho_cos": rho_cos,
        "rho_anchored": rho_anchored,
        "rho_naive": rho_naive,
        "rmse_anchored": rmse_anchored,
        "rmse_naive": rmse_naive,
    }


def validate_two_inputs(cfg: TheoryNetConfig, rng: np.random.Generator) -> tuple:
    x, y = make_correlated_inputs(cfg.d_input, cfg.rho0_validate, rng)
    trials = []
    for _ in range(cfg.n_trials_validate):
        out = simulate_two_inputs(
            x, y, cfg.depth_max, cfg.width, cfg.K,
            cfg.sigma_w, cfg.sigma_b, rng,
        )
        trials.append(out["corr"])
    emp = np.mean(trials, axis=0)
    std = np.std(trials, axis=0)
    th = theory_profile_two_inputs(x, y, cfg.depth_max, cfg.sigma_w, cfg.sigma_b, cfg.n_gh)["corr"]
    return np.arange(1, cfg.depth_max + 1), emp, std, th


# ---------------------------------------------------------------------------
# Correlation analysis helpers
# ---------------------------------------------------------------------------

def _population_corr_matrix(Z: np.ndarray) -> np.ndarray:
    sig = (Z @ Z.T) / Z.shape[1]
    diag = np.sqrt(np.maximum(np.diag(sig), 1e-12))
    return sig / (diag[:, None] * diag[None, :] + 1e-12)


def _pairwise_delta_rho(theta: np.ndarray, rho_mat: np.ndarray):
    delta_pairs, rho_pairs = [], []
    for i in range(len(theta)):
        for j in range(i + 1, len(theta)):
            delta_pairs.append(abs(theta[j] - theta[i]))
            rho_pairs.append(rho_mat[i, j])
    # Enforce rho(0) = 1 (identical inputs on the manifold).
    delta_pairs.append(0.0)
    rho_pairs.append(1.0)
    return np.array(delta_pairs), np.array(rho_pairs)


def _empirical_rho_profile(
    theta: np.ndarray,
    H: np.ndarray,
    delta_grid: np.ndarray,
    cfg: TheoryNetConfig,
) -> np.ndarray:
    """Population correlation vs angular separation, interpolated onto delta_grid."""
    rho_mat = _population_corr_matrix(H)
    dp, rp = _pairwise_delta_rho(theta, rho_mat)
    d_bins, r_bins = _binned_mean(dp, rp, cfg.n_corr_bins, cfg.theta_max)
    return _interp_binned_profile(delta_grid, d_bins, r_bins)


def _binned_mean(
    delta: np.ndarray, rho: np.ndarray, n_bins: int, dmax: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Bin means on [0, dmax]; empty bins are NaN (caller interpolates onto a fixed grid)."""
    bins = np.linspace(0.0, dmax, n_bins + 1)
    centers = 0.5 * (bins[:-1] + bins[1:])
    means = np.full(n_bins, np.nan)
    for b in range(n_bins):
        mask = (delta >= bins[b]) & (delta < bins[b + 1])
        if np.any(mask):
            means[b] = float(np.mean(rho[mask]))
    return centers, means


def _interp_binned_profile(
    delta_grid: np.ndarray, centers: np.ndarray, means: np.ndarray,
) -> np.ndarray:
    valid = np.isfinite(means)
    if not np.any(valid):
        return np.zeros_like(delta_grid)
    c, m = centers[valid], means[valid]
    return np.interp(delta_grid, c, m, left=m[0], right=m[-1])


def correlation_length_halfmax(delta: np.ndarray, rho: np.ndarray) -> float:
    below = np.where(rho <= 0.5)[0]
    if len(below) == 0:
        return float(delta[-1])
    return float(delta[below[0]])


def _rescale01(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    lo, hi = np.nanmin(y), np.nanmax(y)
    if hi - lo < 1e-12:
        return np.zeros_like(y)
    return (y - lo) / (hi - lo)


# ---------------------------------------------------------------------------
# Figure 3 (theory-aligned, four panels)
# ---------------------------------------------------------------------------

def plot_fig3(cfg: TheoryNetConfig | None = None) -> None:
    cfg = cfg or TheoryNetConfig()
    print("  [Fig 3] Regime A network — theory + simulation (all panels)...")
    set_plot_style()
    c = FIG3_COLORS
    rng = np.random.default_rng(0)

    print("    Manifold simulation (multi-seed, H=U)...")
    manifold = run_manifold_validation(cfg, rng)
    delta_grid = manifold["delta_grid"]
    q0 = manifold["q0"]
    var_mean = manifold["var_mean"]

    fig = plt.figure(figsize=(12, 9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.95], hspace=0.38, wspace=0.32)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    depth_colors = c["depth"]
    if len(cfg.layers_plot) > len(depth_colors):
        depth_colors = sns.color_palette("colorblind", len(cfg.layers_plot))

    # ---- (a) rho_L(Delta theta): sim mean +/- std + anchored theory ----
    for i, L in enumerate(cfg.layers_plot):
        d_s, r_mean = manifold["rho_mean"][L]
        _, r_std = manifold["rho_std"][L]
        col = depth_colors[i]
        ax_a.fill_between(
            d_s, r_mean - r_std, r_mean + r_std,
            color=col, alpha=0.18, linewidth=0, zorder=1,
        )
        ax_a.plot(
            d_s, r_mean, color=col, lw=2.0, alpha=0.85, zorder=2,
            label=f"sim $L={L}$",
        )
        _plot_theory_overlay(
            ax_a, delta_grid, manifold["rho_anchored"][L], col, label=f"theory $L={L}$",
        )
    ax_a.set_xlim(0, cfg.theta_max)
    ax_a.set_ylim(-0.05, 1.05)
    ax_a.set_xlabel(r"Angular separation $\Delta\theta$")
    ax_a.set_ylabel(r"Preactivation correlation $\rho_L$")
    ax_a.set_title(r"(a) Manifold $\rho_L(\Delta\theta)$ (anchored theory)")
    ax_a.legend(loc="upper right", fontsize=6.5, frameon=False, ncol=2)
    _despine(ax_a)

    # ---- (b) correlation length & signal vs depth ----
    depths = np.array(cfg.depth_sweep, dtype=float)
    ell_sim = np.array([
        correlation_length_halfmax(*manifold["rho_mean"][int(L)]) for L in depths
    ])
    ell_th = np.array([
        correlation_length_halfmax(delta_grid, manifold["rho_anchored"][int(L)])
        for L in depths
    ])
    sig_sim = np.sqrt(var_mean[np.array(depths, dtype=int) - 1])
    sig_th = np.sqrt(
        _sigmaxx_sequence(int(max(depths)), cfg.sigma_w, cfg.sigma_b, q0=q0, n_gh=cfg.n_gh)[
            np.array(depths, dtype=int) - 1
        ]
    )

    ax_b.plot(depths, _rescale01(ell_sim), "o-", color=c["ell"], lw=2.2, ms=5,
              markerfacecolor="white", markeredgewidth=1.2, markeredgecolor=c["ell"],
              label=r"$\ell_L$ sim")
    ax_b.plot(depths, _rescale01(ell_th), "s--", color=c["theory"], lw=2, ms=4,
              label=r"$\ell_L$ theory")
    ax_b.plot(depths, _rescale01(sig_sim), "o-", color=c["signal"], lw=2.2, ms=5,
              markerfacecolor="white", markeredgewidth=1.2, markeredgecolor=c["signal"],
              label=r"$\sqrt{\Sigma_{xx}}$ sim")
    ax_b.plot(depths, _rescale01(sig_th), "s--", color=c["accent"], lw=2, ms=4,
              label=r"$\sqrt{\Sigma_{xx}}$ theory")
    ax_b.set_xlabel("Depth $L$")
    ax_b.set_ylabel("Rescaled value")
    ax_b.set_title(r"(b) $\ell_L$ and signal vs depth")
    ax_b.legend(loc="upper right", fontsize=7, frameon=False)
    _despine(ax_b)

    # ---- (c) two-input validation ----
    print("    Two-input validation...")
    layers, emp, std, th = validate_two_inputs(cfg, rng)
    ax_c.errorbar(layers, emp, yerr=std, fmt="o", capsize=3, ms=5,
                  color=c["sim"], ecolor=c["sim"], mfc="white", mec=c["sim"], mew=1.2,
                  label="simulation")
    ax_c.plot(layers, th, "-", color=c["theory"], lw=2.2, label="Gaussian recursion")
    ax_c.set_xlabel("Layer $L$")
    ax_c.set_ylabel(r"$\rho_L$")
    ax_c.set_title(r"(c) Two-input check ($\rho_0=0.3$)")
    ax_c.legend(loc="best", fontsize=8, frameon=False)
    _despine(ax_c)

    # ---- (d) signal vs decorrelation trade-off ----
    sigma_range = np.linspace(0.5, 2.5, cfg.tradeoff_n_sigma)
    final_rho, final_sig = [], []
    for sw in sigma_range:
        final_rho.append(rhoL_from_rho0(cfg.tradeoff_rho0, cfg.tradeoff_depth, sw, cfg.sigma_b, cfg.n_gh))
        final_sig.append(float(np.sqrt(_sigmaxx_sequence(cfg.tradeoff_depth, sw, cfg.sigma_b, cfg.n_gh)[-1])))
    ax2 = ax_d.twinx()
    ax_d.plot(sigma_range, final_rho, "-", color=c["rho"], lw=2.2, label=r"$\rho_L$")
    ax2.plot(sigma_range, final_sig, "--", color=c["signal"], lw=2.2, label=r"$\sqrt{\Sigma_{xx}}$")
    ax_d.axvline(cfg.sigma_w, color=c["accent"], ls=":", lw=1.6)
    ax_d.text(cfg.sigma_w, 0.97, rf"$\sigma_w={cfg.sigma_w}$",
              transform=ax_d.get_xaxis_transform(), fontsize=8, ha="center", va="top", color=c["accent"])
    ax_d.set_xlabel(r"Weight scale $\sigma_w$")
    ax_d.set_ylabel(r"Final $\rho_L$", color=c["rho"])
    ax2.set_ylabel(r"Final $\sqrt{\Sigma_{xx}}$", color=c["signal"])
    ax_d.tick_params(axis="y", labelcolor=c["rho"])
    ax2.tick_params(axis="y", labelcolor=c["signal"])
    lines1, lab1 = ax_d.get_legend_handles_labels()
    lines2, lab2 = ax2.get_legend_handles_labels()
    ax_d.legend(lines1 + lines2, lab1 + lab2, loc="center right", fontsize=7, frameon=False)
    ax_d.set_title(rf"(d) Trade-off ($L={cfg.tradeoff_depth}$, $\rho_0={cfg.tradeoff_rho0}$)")
    _despine(ax_d, twin_ax=ax2)

    save_publication("fig_3", dpi=200)
    print("    [OK] overleaf/fig_3.pdf")


# ---------------------------------------------------------------------------
# Supplementary figures (same kernels)
# ---------------------------------------------------------------------------

def generate_fig_s2(cfg: TheoryNetConfig, fast: bool) -> None:
    cfg_v = cfg
    if fast:
        cfg_v = TheoryNetConfig(depth_max=6, n_trials_validate=2, width=3000, K=512, d_input=256)
    set_plot_style()
    rng = np.random.default_rng(0)
    layers, emp, std, th = validate_two_inputs(cfg_v, rng)
    fig, ax = plt.subplots(figsize=(7, 5))
    c = FIG3_COLORS
    ax.errorbar(layers, emp, yerr=std, fmt="o", capsize=4, ms=6, color=c["sim"], label="simulation")
    ax.plot(layers, th, "-", color=c["theory"], lw=2.5, label="Gaussian recursion")
    ax.set_xlabel("Layer $L$")
    ax.set_ylabel(r"$\rho_L$")
    ax.set_title(r"Regime A validation ($\sigma_w=1.2$, $\rho_0=0.3$, large $K$)")
    ax.legend(frameon=False)
    _despine(ax)
    fig.tight_layout()
    save_publication("fig_s2", dpi=200)


def generate_fig_s4(cfg: TheoryNetConfig) -> None:
    """rho0 -> rho_L deformation (theory only)."""
    set_plot_style()
    depths = (3, 7, 10) if cfg.depth_max >= 10 else (3, 5, cfg.depth_max)
    rho0_grid = np.linspace(0.0, 0.999, 120)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for ax, L in zip(axes, depths):
        ys = [rhoL_from_rho0(r, L, cfg.sigma_w, cfg.sigma_b, cfg.n_gh) for r in rho0_grid]
        ax.plot(rho0_grid, ys, lw=2, color=FIG3_COLORS["sim"])
        ax.plot([0, 1], [0, 1], "k--", alpha=0.35, lw=1)
        ax.set_title(f"$L={L}$")
        ax.set_xlabel(r"$\rho_0$")
        ax.grid(False)
        _despine(ax)
    axes[0].set_ylabel(r"$\rho_L$")
    fig.suptitle(r"Correlation deformation $\rho_0 \to \rho_L$ (theory)", y=1.02)
    fig.tight_layout()
    save_publication("fig_s4", dpi=200)


def generate_fig_s7(cfg: TheoryNetConfig, rng: np.random.Generator) -> None:
    """Manifold validation: input kernel, anchored vs naive, residuals, RMSE."""
    print("  [Fig S7] Manifold validation...")
    val = run_manifold_validation(cfg, rng)
    delta_grid = val["delta_grid"]
    set_plot_style()
    c = FIG3_COLORS
    layers = cfg.layers_plot
    depth_colors = c["depth"]
    if len(layers) > len(depth_colors):
        depth_colors = sns.color_palette("colorblind", len(layers))

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

    ax_a.plot(delta_grid, val["rho_in"], color=c["sim"], lw=2.2, label=r"sim $\rho_{\mathrm{in}}$")
    ax_a.plot(delta_grid, val["rho_cos"], "--", color=c["accent"], lw=2, label=r"$\cos\Delta\theta$")
    ax_a.set_xlim(0, cfg.theta_max)
    ax_a.set_ylim(-0.05, 1.05)
    ax_a.set_xlabel(r"$\Delta\theta$")
    ax_a.set_ylabel(r"$\rho_{\mathrm{in}}$")
    ax_a.set_title(r"(a) Input kernel")
    ax_a.legend(fontsize=7, frameon=False, loc="upper right")
    _despine(ax_a)

    for i, L in enumerate(layers):
        col = depth_colors[i]
        d_s, r_mean = val["rho_mean"][L]
        _, r_std = val["rho_std"][L]
        ax_b.fill_between(d_s, r_mean - r_std, r_mean + r_std, color=col, alpha=0.15, lw=0)
        ax_b.plot(d_s, r_mean, color=col, lw=2, label=rf"sim $L={L}$")
        _plot_theory_overlay(ax_b, delta_grid, val["rho_anchored"][L], col, label=rf"anch.\ $L={L}$" if i == 0 else None)
        ax_b.plot(
            delta_grid, val["rho_naive"][L], ":", color=col, lw=1.8, alpha=0.85,
            label=rf"naive $L={L}$" if i == 0 else None,
        )
    ax_b.set_xlim(0, cfg.theta_max)
    ax_b.set_ylim(-0.05, 1.05)
    ax_b.set_xlabel(r"$\Delta\theta$")
    ax_b.set_ylabel(r"$\rho_L$")
    ax_b.set_title(r"(b) Anchored vs naive theory")
    ax_b.legend(fontsize=6, frameon=False, ncol=2, loc="upper right")
    _despine(ax_b)

    for i, L in enumerate(layers):
        col = depth_colors[i]
        _, r_mean = val["rho_mean"][L]
        resid = np.abs(r_mean - val["rho_anchored"][L])
        ax_c.plot(delta_grid, resid, color=col, lw=2, label=f"$L={L}$")
    ax_c.set_xlim(0, cfg.theta_max)
    ax_c.set_xlabel(r"$\Delta\theta$")
    ax_c.set_ylabel(r"$|\rho_{\mathrm{sim}}-\rho_{\mathrm{th}}|$")
    ax_c.set_title(r"(c) Anchored residual")
    ax_c.legend(fontsize=7, frameon=False)
    _despine(ax_c)

    depths = np.arange(1, cfg.depth_max + 1)
    rmse_a = [val["rmse_anchored"][int(L)] for L in depths]
    rmse_n = [val["rmse_naive"][int(L)] for L in depths]
    ax_d.plot(depths, rmse_a, "o-", color=c["sim"], lw=2.2, ms=5, label="anchored")
    ax_d.plot(depths, rmse_n, "s--", color=c["theory"], lw=2, ms=4, label="naive")
    ax_d.set_xlabel("Depth $L$")
    ax_d.set_ylabel("RMSE")
    ax_d.set_title(r"(d) Profile RMSE vs depth")
    ax_d.legend(fontsize=7, frameon=False)
    _despine(ax_d)

    fig.tight_layout()
    save_publication("fig_s7", dpi=200)


def generate_fig_s8(cfg: TheoryNetConfig, rng: np.random.Generator) -> None:
    """Variance match and anchor-layer ablation."""
    print("  [Fig S8] Variance + anchor ablation...")
    val = run_manifold_validation(cfg, rng)
    delta_grid = val["delta_grid"]
    target_L = min(8, cfg.depth_max)
    set_plot_style()
    c = FIG3_COLORS

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    ax_sig, ax_abl = axes

    depths = np.arange(1, cfg.depth_max + 1)
    sig_sim = np.sqrt(val["var_mean"])
    sig_th = np.sqrt(
        _sigmaxx_sequence(cfg.depth_max, cfg.sigma_w, cfg.sigma_b, q0=val["q0"], n_gh=cfg.n_gh)
    )
    ax_sig.plot(depths, sig_sim, "o-", color=c["signal"], lw=2.2, ms=5, label="simulation")
    ax_sig.plot(depths, sig_th, "s--", color=c["accent"], lw=2, ms=4, label="theory")
    ax_sig.set_xlabel("Depth $L$")
    ax_sig.set_ylabel(r"$\sqrt{\Sigma_{xx}}$")
    ax_sig.set_title(r"(a) Signal vs depth")
    ax_sig.legend(fontsize=7, frameon=False)
    _despine(ax_sig)

    _, r_sim = val["rho_mean"][target_L]
    ax_abl.plot(delta_grid, r_sim, "k-", lw=2.5, label=rf"sim $L={target_L}$", zorder=3)
    anchor_layers = tuple(a for a in (1, 2, 4) if a <= cfg.depth_max and a < target_L)
    abl_colors = sns.color_palette("colorblind", max(len(anchor_layers), 1))
    for i, aL in enumerate(anchor_layers):
        d_a, r_a = val["rho_mean"][aL]
        r_th = theory_rho_vs_delta_anchored(
            delta_grid, d_a, r_a, target_L, cfg,
            var_seq=val["var_mean"][:target_L], q0=val["q0"], anchor_L=aL,
        )
        ax_abl.plot(
            delta_grid, r_th, "--", color=abl_colors[i], lw=2,
            label=rf"anchor $L={aL}\!\to\!{target_L}$",
        )
    ax_abl.set_xlim(0, cfg.theta_max)
    ax_abl.set_ylim(-0.05, 1.05)
    ax_abl.set_xlabel(r"$\Delta\theta$")
    ax_abl.set_ylabel(r"$\rho_L$")
    ax_abl.set_title(rf"(b) Anchor ablation ($L={target_L}$)")
    ax_abl.legend(fontsize=7, frameon=False, loc="upper right")
    _despine(ax_abl)

    fig.tight_layout()
    save_publication("fig_s8", dpi=200)


def generate_fig_s9(cfg: TheoryNetConfig, rng: np.random.Generator, fast: bool) -> None:
    """Finite-size robustness: RMSE at L=8 vs K and width."""
    print("  [Fig S9] Finite-size robustness...")
    target_L = min(8, cfg.depth_max)
    set_plot_style()
    c = FIG3_COLORS

    if fast:
        k_values = (512, 1024)
        width_values = (3000, 6000)
    else:
        k_values = (512, 1024, 2048)
        width_values = (3000, 6000, 12000)

    rmse_k, rmse_w = [], []
    for K in k_values:
        cfg_k = replace(cfg, K=K)
        val_k = run_manifold_validation(cfg_k, np.random.default_rng(1))
        rmse_k.append(val_k["rmse_anchored"][target_L])

    for width in width_values:
        cfg_w = replace(cfg, width=width)
        val_w = run_manifold_validation(cfg_w, np.random.default_rng(2))
        rmse_w.append(val_w["rmse_anchored"][target_L])

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ax_k, ax_w = axes
    ax_k.plot(list(k_values), rmse_k, "o-", color=c["sim"], lw=2.2, ms=6)
    ax_k.set_xlabel("Fan-in $K$")
    ax_k.set_ylabel(rf"RMSE at $L={target_L}$")
    ax_k.set_title("(a) vs fan-in $K$")
    _despine(ax_k)

    ax_w.plot(list(width_values), rmse_w, "s-", color=c["theory"], lw=2.2, ms=6)
    ax_w.set_xlabel("Layer width")
    ax_w.set_ylabel(rf"RMSE at $L={target_L}$")
    ax_w.set_title("(b) vs layer width")
    _despine(ax_w)

    fig.tight_layout()
    save_publication("fig_s9", dpi=200)


def generate_fig_s6(cfg: TheoryNetConfig, fast: bool) -> None:
    n = 20 if fast else cfg.tradeoff_n_sigma
    set_plot_style()
    c = FIG3_COLORS
    sigma_range = np.linspace(0.5, 2.5, n)
    fig, ax = plt.subplots(figsize=(7, 5))
    final_rho, final_sig = [], []
    for sw in sigma_range:
        final_rho.append(rhoL_from_rho0(cfg.tradeoff_rho0, cfg.tradeoff_depth, sw, cfg.sigma_b, cfg.n_gh))
        final_sig.append(float(np.sqrt(_sigmaxx_sequence(cfg.tradeoff_depth, sw, cfg.sigma_b, cfg.n_gh)[-1])))
    ax2 = ax.twinx()
    ax.plot(sigma_range, final_rho, "-", color=c["rho"], lw=2.2, label=r"$\rho_L$")
    ax2.plot(sigma_range, final_sig, "--", color=c["signal"], lw=2.2, label=r"$\sqrt{\Sigma_{xx}}$")
    ax.axvline(cfg.sigma_w, color=c["accent"], ls=":", lw=1.6)
    ax.set_xlabel(r"$\sigma_w$")
    ax.set_ylabel(r"$\rho_L$", color=c["rho"])
    ax2.set_ylabel(r"$\sqrt{\Sigma_{xx}}$", color=c["signal"])
    lines1, lab1 = ax.get_legend_handles_labels()
    lines2, lab2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, lab1 + lab2, loc="center right", frameon=False)
    _despine(ax, twin_ax=ax2)
    fig.tight_layout()
    save_publication("fig_s6", dpi=200)


def generate_supplementary(fast: bool = False) -> None:
    cfg = TheoryNetConfig()
    if fast:
        cfg = TheoryNetConfig(
            depth_max=8, n_theta=50, width=3000, K=512, d_input=256,
            n_trials_validate=2, tradeoff_n_sigma=20, n_seeds=2,
            layers_plot=(1, 4, 8),
        )
    os.makedirs(_figures_dir(), exist_ok=True)
    os.makedirs(_overleaf_dir(), exist_ok=True)
    rng = np.random.default_rng(0)
    generate_fig_s2(cfg, fast)
    generate_fig_s4(cfg)
    generate_fig_s6(cfg, fast)
    generate_fig_s7(cfg, rng)
    generate_fig_s8(cfg, rng)
    generate_fig_s9(cfg, rng, fast)
    print("  [supp] fig_s3 (Regime B) skipped — use main.py if needed; fig_s5 optional")


def _fast_cfg() -> TheoryNetConfig:
    return TheoryNetConfig(
        depth_max=6,
        n_theta=50,
        width=3000,
        K=512,
        d_input=256,
        layers_plot=(1, 3, 6),
        depth_sweep=tuple(range(1, 7)),
        n_trials_validate=2,
        tradeoff_n_sigma=20,
        n_seeds=2,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Theory-aligned publication figures.")
    parser.add_argument("--target", choices=["main", "supp", "all"], default="all")
    parser.add_argument("--fast", action="store_true")
    parser.add_argument(
        "--theta-max",
        type=float,
        default=None,
        metavar="RAD",
        help="Manifold arc length in radians for panel (a) "
             "(default pi = semicircle; use pi/2 for quarter-circle).",
    )
    args = parser.parse_args()
    cfg = _fast_cfg() if args.fast else TheoryNetConfig()
    if args.theta_max is not None:
        cfg = replace(cfg, theta_max=args.theta_max)

    if args.target in ("main", "all"):
        print("=" * 60 + "\nFig. 3\n" + "=" * 60)
        plot_fig3(cfg)
    if args.target in ("supp", "all"):
        print("=" * 60 + "\nSupplementary\n" + "=" * 60)
        generate_supplementary(fast=args.fast)


if __name__ == "__main__":
    main()

"""
Extension panels for manuscript Fig. 3.

Rows compare tanh, erf, ReLU, and softplus transfer functions. For each transfer function,
the figure shows GP samples generated from the mean-field preactivation kernel,
matching random-network neuron examples, and theory-vs-network preactivation
correlations across layers.

Run from project root:
    python code/fig3_extension.py
"""

from __future__ import annotations

import os
import math
from functools import lru_cache

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from numpy.polynomial.hermite import hermgauss

# ------------------------------- knobs ------------------------------------
QUICK = True

# High-gain settings used for the exploratory transfer-function comparison.
SIGMA_W = 3.0
SIGMA_B = 0.001
K = 512 if QUICK else 1024
WIDTH = 1800 if QUICK else 5000
D_INPUT = 256 if QUICK else 512
DEPTH_MAX = 8
LAYERS_PLOT = (1, 4, 8)
N_THETA = 110
N_BINS = 48
N_SEEDS = 5 if QUICK else 8
N_EXAMPLES = 3
N_GH = 40
THETA_MAX = np.pi
FIELD_THRESHOLD_FRAC = 0.2
LOG_ACTIVITY_FLOOR = 1e-6
ERF_GAMMA = 1.0
RELU_BIAS = -0.15
SOFTPLUS_BETA = 5.0
SOFTPLUS_BIAS = -0.25
RNG_SEED = 2
ACTIVATIONS = ("tanh", "erf", "relu", "softplus")
ACTIVATION_LABELS = {
    "tanh": "tanh",
    "erf": rf"erf($\gamma x$), $\gamma={ERF_GAMMA:g}$",
    "relu": rf"ReLU($x{RELU_BIAS:+g}$)",
    "softplus": rf"centered softplus($\beta(x{SOFTPLUS_BIAS:+g})$)",
}

_OUT_DIR = os.environ.get(
    "PAPER_BUILD_THEORY_DIR",
    os.path.join(os.path.dirname(__file__), "_build", "theory"),
)
OUT = os.path.join(_OUT_DIR, "fig3_extension.pdf")


# ---------------------------- theory helpers ------------------------------
@lru_cache(maxsize=None)
def gh_nodes(n_gh: int):
    return hermgauss(n_gh)


def phi(x: np.ndarray, activation: str) -> np.ndarray:
    if activation == "tanh":
        return np.tanh(x)
    if activation == "erf":
        return np.vectorize(math.erf)(ERF_GAMMA * x).astype(float)
    if activation == "relu":
        return np.maximum(x + RELU_BIAS, 0.0)
    if activation == "softplus":
        y = np.logaddexp(0.0, SOFTPLUS_BETA * (x + SOFTPLUS_BIAS)) / SOFTPLUS_BETA
        return y - np.mean(y)
    raise ValueError(f"unknown activation: {activation}")


def gh_phi2(var: float, activation: str, n_gh: int = N_GH) -> float:
    if var <= 0:
        return 0.0
    x, w = gh_nodes(n_gh)
    u = np.sqrt(2 * var) * x
    if activation == "softplus":
        y = np.logaddexp(0.0, SOFTPLUS_BETA * (u + SOFTPLUS_BIAS)) / SOFTPLUS_BETA
        mu = float(np.sum(w * y) / np.sqrt(np.pi))
        return float(np.sum(w * (y - mu) ** 2) / np.sqrt(np.pi))
    return float(np.sum(w * phi(u, activation) ** 2) / np.sqrt(np.pi))


def gh_phi_phi(a: float, b: float, c: float, activation: str, n_gh: int = N_GH) -> float:
    if a <= 0 or b <= 0:
        return 0.0
    rho = float(np.clip(c / np.sqrt(a * b), -1, 1))
    s = np.sqrt(max(1 - rho * rho, 0.0))
    x, w = gh_nodes(n_gh)
    xi = np.sqrt(2) * x
    xi1 = xi[:, None]
    xi2 = xi[None, :]
    weight = (w[:, None] * w[None, :]) / np.pi
    u = np.sqrt(a) * xi1
    v = np.sqrt(b) * (rho * xi1 + s * xi2)
    if activation == "softplus":
        yu = np.logaddexp(0.0, SOFTPLUS_BETA * (u + SOFTPLUS_BIAS)) / SOFTPLUS_BETA
        yv = np.logaddexp(0.0, SOFTPLUS_BETA * (v + SOFTPLUS_BIAS)) / SOFTPLUS_BETA
        mu_u = float(np.sum(weight * yu))
        mu_v = float(np.sum(weight * yv))
        return float(np.sum(weight * (yu - mu_u) * (yv - mu_v)))
    return float(np.sum(weight * phi(u, activation) * phi(v, activation)))


def var_sequence(depth: int, q0: float, activation: str) -> np.ndarray:
    """Preactivation variance q_l = Sigma_xx^(l), with l starting at 1."""
    q = SIGMA_W**2 * q0 + SIGMA_B**2
    out = [q]
    for _ in range(1, depth):
        q = SIGMA_W**2 * gh_phi2(q, activation) + SIGMA_B**2
        out.append(q)
    return np.array(out, dtype=float)


def theory_profile(delta: np.ndarray, layer: int, q0: float, activation: str) -> np.ndarray:
    """Pure-NNGP preactivation correlation profile from rho_0=cos(Delta theta)."""
    qs = var_sequence(layer, q0, activation)
    out = np.empty_like(delta, dtype=float)
    for i, dtheta in enumerate(delta):
        sxy = np.cos(float(dtheta)) * qs[0]
        rho = sxy / qs[0]
        for ell in range(1, layer):
            sxy = SIGMA_W**2 * gh_phi_phi(qs[ell - 1], qs[ell - 1], sxy, activation) + SIGMA_B**2
            rho = sxy / qs[ell]
        out[i] = rho
    return out


def gp_covariance(theta: np.ndarray, layer: int, q0: float, activation: str) -> np.ndarray:
    """Covariance matrix Sigma_L(theta, theta') = q_L rho_L(theta, theta')."""
    qs = var_sequence(layer, q0, activation)
    step = float(theta[1] - theta[0])
    lag = np.abs(np.subtract.outer(np.arange(len(theta)), np.arange(len(theta))))
    rho_lag = theory_profile(step * np.arange(len(theta)), layer, q0, activation)
    cov = qs[layer - 1] * rho_lag[lag]
    cov = 0.5 * (cov + cov.T)

    # Quadrature and finite-grid approximations can introduce tiny non-PSD modes.
    evals, evecs = np.linalg.eigh(cov)
    evals = np.clip(evals, 1e-10, None)
    return (evecs * evals) @ evecs.T


# --------------------------- simulation helpers ----------------------------
def arc_manifold(d: int, n: int, rng: np.random.Generator):
    x = rng.normal(size=d)
    x /= np.linalg.norm(x)
    y = rng.normal(size=d)
    y -= x * (x @ y)
    y /= np.linalg.norm(y)
    theta = np.linspace(0, THETA_MAX, n, endpoint=False)
    u = np.array([np.cos(t) * x + np.sin(t) * y for t in theta])
    return theta, u


def sparse_layer(h: np.ndarray, rng: np.random.Generator):
    n, nprev = h.shape
    parents = rng.integers(0, nprev, size=(WIDTH, K))
    weights = rng.normal(0, SIGMA_W / np.sqrt(K), size=(WIDTH, K))
    bias = rng.normal(0, SIGMA_B, size=WIDTH)
    z = np.empty((n, WIDTH))
    for j in range(WIDTH):
        z[:, j] = (h[:, parents[j]] * weights[j]).sum(axis=1) + bias[j]
    return z


def rho_vs_delta(theta: np.ndarray, z: np.ndarray):
    sig = (z @ z.T) / z.shape[1]
    den = np.sqrt(np.maximum(np.diag(sig), 1e-12))
    rho = sig / (den[:, None] * den[None, :] + 1e-12)

    dp, rp = [], []
    for i in range(len(theta)):
        for j in range(i + 1, len(theta)):
            dp.append(abs(theta[j] - theta[i]))
            rp.append(rho[i, j])
    dp.append(0.0)
    rp.append(1.0)
    dp, rp = np.array(dp), np.array(rp)

    edges = np.linspace(0, THETA_MAX, N_BINS + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    means = np.full(N_BINS, np.nan)
    for b in range(N_BINS):
        mask = (dp >= edges[b]) & (dp < edges[b + 1])
        if np.any(mask):
            means[b] = rp[mask].mean()
    ok = np.isfinite(means)
    grid = np.linspace(0, THETA_MAX, N_THETA)
    return grid, np.interp(grid, centers[ok], means[ok], left=means[ok][0], right=means[ok][-1])


def run_activation(theta: np.ndarray, u: np.ndarray, activation: str, rng: np.random.Generator):
    """Simulate manifold responses and retain example preactivations."""
    rho_runs = {layer: [] for layer in LAYERS_PLOT}
    examples = {}
    field_stats = {
        layer: {"coverage": [], "n_fields": [], "widths": [], "gaps": [], "log_activity": []}
        for layer in LAYERS_PLOT
    }
    for _ in range(N_SEEDS):
        sr = np.random.default_rng(int(rng.integers(2**31)))
        h = u.copy()
        for ell in range(1, DEPTH_MAX + 1):
            z = sparse_layer(h, sr)
            if ell in LAYERS_PLOT:
                _, rho = rho_vs_delta(theta, z)
                rho_runs[ell].append(rho)
                update_field_stats(field_stats[ell], phi(z, activation), theta)
                if ell not in examples:
                    idx = sr.choice(z.shape[1], size=N_EXAMPLES, replace=False)
                    examples[ell] = z[:, idx].T
            h = phi(z, activation)

    rho_mean = {layer: np.mean(rho_runs[layer], axis=0) for layer in LAYERS_PLOT}
    rho_std = {layer: np.std(rho_runs[layer], axis=0) for layer in LAYERS_PLOT}
    return rho_mean, rho_std, examples, finalize_field_stats(field_stats)


def segment_bounds(mask: np.ndarray) -> np.ndarray:
    """Start/stop indices of contiguous True segments, matching code_Rich/place_stats.py."""
    included = mask.astype(int)
    change = np.diff(np.concatenate([[0], included, [0]]))
    start = np.flatnonzero(change == 1)
    stop = np.flatnonzero(change == -1)
    return np.array(list(zip(start, stop)), dtype=int)


def update_field_stats(stats: dict[str, list], rates: np.ndarray, theta: np.ndarray) -> None:
    """Collect Fig. 2-style place-field summary statistics for post-nonlinearity activity."""
    dtheta = float(np.mean(np.diff(theta)))
    positive_rates = np.maximum(rates, 0.0)
    stats["log_activity"].extend(np.log10(positive_rates[positive_rates > LOG_ACTIVITY_FLOOR]).tolist())

    for rate in positive_rates.T:
        peak = float(np.max(rate))
        if peak <= LOG_ACTIVITY_FLOOR:
            stats["coverage"].append(0.0)
            stats["n_fields"].append(0)
            continue

        above = rate > FIELD_THRESHOLD_FRAC * peak
        bounds = segment_bounds(above)
        widths = (bounds[:, 1] - bounds[:, 0]) * dtheta if len(bounds) else np.array([])
        gaps = (bounds[1:, 0] - bounds[:-1, 1]) * dtheta if len(bounds) > 1 else np.array([])

        stats["coverage"].append(float(np.mean(above)))
        stats["n_fields"].append(int(len(bounds)))
        stats["widths"].extend(widths.tolist())
        stats["gaps"].extend(gaps.tolist())


def finalize_field_stats(field_stats: dict[int, dict[str, list]]) -> dict[int, dict[str, np.ndarray]]:
    out = {}
    for layer, stats in field_stats.items():
        out[layer] = {key: np.asarray(values, dtype=float) for key, values in stats.items()}
    return out


def sample_gp_examples(theta: np.ndarray, layer: int, q0: float, activation: str, rng: np.random.Generator):
    cov = gp_covariance(theta, layer, q0, activation)
    return rng.multivariate_normal(
        mean=np.zeros(len(theta)),
        cov=cov,
        size=N_EXAMPLES,
        check_valid="ignore",
    )


def standardize_rows(curves: np.ndarray) -> np.ndarray:
    centered = curves - curves.mean(axis=1, keepdims=True)
    scale = centered.std(axis=1, keepdims=True)
    return centered / np.maximum(scale, 1e-12)


def stacked_curves(curves_by_layer: dict[int, np.ndarray], transform=None) -> dict[int, np.ndarray]:
    out = {}
    for layer, curves in curves_by_layer.items():
        transformed = transform(curves) if transform is not None else curves
        out[layer] = standardize_rows(transformed)
    return out


def plot_stacked_examples(ax, theta: np.ndarray, curves_by_layer: dict[int, np.ndarray], colors) -> None:
    offsets = {layer: i * 3.2 for i, layer in enumerate(reversed(LAYERS_PLOT))}
    for layer in LAYERS_PLOT:
        offset = offsets[layer]
        for k, curve in enumerate(curves_by_layer[layer]):
            ax.plot(theta, curve + offset, color=colors[k], lw=1.2)
        ax.text(theta[-1] + 0.03, offset, f"L={layer}", va="center", fontsize=7)
    ax.axvline(theta[0], color="0.85", lw=0.6)
    ax.set_xlim(theta[0], theta[-1] + 0.22)
    ax.set_yticks([])


def plot_hist_overlay(ax, values_by_layer: dict[int, np.ndarray], bins, colors, xlabel: str) -> None:
    for color, layer in zip(colors, LAYERS_PLOT):
        values = values_by_layer[layer]
        values = values[np.isfinite(values)]
        if values.size == 0:
            continue
        ax.hist(
            values,
            bins=bins,
            density=True,
            histtype="step",
            lw=1.4,
            color=color,
            label=f"L={layer}",
        )
    ax.set_xlabel(xlabel)
    ax.set_ylabel("density")


def plot_field_stat_panels(axes_row, field_stats: dict[int, dict[str, np.ndarray]], colors) -> None:
    stat_specs = (
        ("coverage", np.linspace(0, 1, 22), "coverage"),
        ("n_fields", np.arange(-0.5, 18.5, 1), "# fields"),
        ("widths", np.linspace(0, THETA_MAX, 36), "field width"),
        ("gaps", np.linspace(0, THETA_MAX, 36), "gap width"),
        ("log_activity", np.linspace(-6, 1, 36), r"$\log_{10}$ activity"),
    )
    for ax, (key, bins, xlabel) in zip(axes_row, stat_specs):
        values_by_layer = {layer: field_stats[layer][key] for layer in LAYERS_PLOT}
        plot_hist_overlay(ax, values_by_layer, bins, colors, xlabel)


# -------------------------------- plotting ---------------------------------
def main() -> None:
    sns.set_style("white")
    plt.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 7,
    })

    rng = np.random.default_rng(RNG_SEED)
    theta, u = arc_manifold(D_INPUT, N_THETA, rng)
    delta = np.linspace(0, THETA_MAX, N_THETA)
    q0 = float(np.mean(u * u))
    layer_colors = sns.color_palette("colorblind", len(LAYERS_PLOT))
    example_colors = plt.cm.viridis(np.linspace(0.15, 0.85, N_EXAMPLES))

    fig, axes = plt.subplots(
        len(ACTIVATIONS),
        10,
        figsize=(27.5, 8.8),
        constrained_layout=True,
    )

    column_titles = (
        "GP preactivation",
        "GP after nonlinearity",
        "Network preactivation",
        "Network after nonlinearity",
        "Correlation: theory vs network",
        "Field coverage",
        "# place fields",
        "Place-field width",
        "Gap width",
        "Log activity",
    )

    for row, activation in enumerate(ACTIVATIONS):
        act_rng = np.random.default_rng(RNG_SEED + 1000 * row)
        rho_mean, rho_std, network_pre, field_stats = run_activation(theta, u, activation, act_rng)
        gp_pre = {
            layer: sample_gp_examples(theta, layer, q0, activation, act_rng)
            for layer in LAYERS_PLOT
        }

        panels = (
            stacked_curves(gp_pre),
            stacked_curves(gp_pre, transform=lambda z, act=activation: phi(z, act)),
            stacked_curves(network_pre),
            stacked_curves(network_pre, transform=lambda z, act=activation: phi(z, act)),
        )
        for col, curves_by_layer in enumerate(panels):
            ax = axes[row, col]
            plot_stacked_examples(ax, theta, curves_by_layer, example_colors)
            if row == 0:
                ax.set_title(column_titles[col])
            if col == 0:
                ax.set_ylabel(ACTIVATION_LABELS[activation])

        ax_corr = axes[row, 4]
        for color, layer in zip(layer_colors, LAYERS_PLOT):
            m = rho_mean[layer]
            s = rho_std[layer]
            th = theory_profile(delta, layer, q0, activation)
            ax_corr.fill_between(delta, m - s, m + s, color=color, alpha=0.12, lw=0)
            ax_corr.plot(delta, m, color=color, lw=1.6, label=f"sim L={layer}")
            ax_corr.plot(delta, th, color=color, lw=1.6, ls="--", label=f"theory L={layer}")
        ax_corr.set_xlim(0, THETA_MAX)
        ax_corr.set_ylim(-1.05, 1.08)
        ax_corr.set_ylabel(r"$\rho_L$")
        if row == 0:
            ax_corr.set_title(column_titles[4])
            ax_corr.legend(ncol=2, frameon=False, fontsize=6, loc="lower left")

        plot_field_stat_panels(axes[row, 5:], field_stats, layer_colors)
        for col in range(5, 10):
            if row == 0:
                axes[row, col].set_title(column_titles[col])
        if row == 0:
            axes[row, 5].legend(frameon=False, fontsize=6, loc="upper right")

    for ax in fig.axes:
        if ax.axison:
            ax.grid(True, alpha=0.22, lw=0.5)
            sns.despine(ax=ax)
    for col, ax in enumerate(axes[-1, :]):
        if col < 4:
            ax.set_xlabel(r"Input coordinate $\theta$")
        elif col == 4:
            ax.set_xlabel(r"$\Delta\theta$")
    fig.suptitle(
        "Fig. 3 extension: GP samples, network examples, NNGP checks, and place-field statistics",
        fontsize=12,
    )

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight")
    fig.savefig(OUT.replace(".pdf", ".png"), dpi=170, bbox_inches="tight")
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()

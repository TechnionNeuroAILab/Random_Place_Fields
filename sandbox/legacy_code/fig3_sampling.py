"""
Sample preactivation fields from mean-field GP kernels.

Rows compare tanh, erf, ReLU, and softplus nonlinearities. For each
nonlinearity, the mean-field preactivation correlation rho_L(theta, theta') is
used as a Gaussian-process covariance over a 1D input manifold and compared with
finite random-network neuron examples.

Run:
    python code/fig3_sampling.py

Outputs:
    overleaf/fig3_sampling.png
    overleaf/fig3_sampling.pdf
"""
from __future__ import annotations

import math
import os
from functools import lru_cache

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from numpy.polynomial.hermite import hermgauss

SIGMA_W, SIGMA_B = 3.0, 0.001
K = 512
WIDTH = 1400
D_INPUT = 256
DEPTH_MAX = 8
LAYERS_PLOT = (1, 4, 8)
N_THETA = 110
N_EXAMPLES = 3
N_GH = 40
THETA_MAX = np.pi
ERF_GAMMA = 1.0
RELU_BIAS = -0.15
SOFTPLUS_BETA = 5.0
SOFTPLUS_BIAS = -0.25
RNG_SEED = 3
ACTIVATIONS = ("tanh", "erf", "relu", "softplus")
ACTIVATION_LABELS = {
    "tanh": "tanh",
    "erf": rf"erf($\gamma x$), $\gamma={ERF_GAMMA:g}$",
    "relu": rf"ReLU($x{RELU_BIAS:+g}$)",
    "softplus": rf"centered softplus($\beta(x{SOFTPLUS_BIAS:+g})$)",
}

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CODE_DIR, ".."))
OVERLEAF_DIR = os.path.join(PROJECT_ROOT, "overleaf")
OUT_STEM = os.path.join(OVERLEAF_DIR, "fig3_sampling")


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


@lru_cache(maxsize=None)
def _hermgauss(n: int = N_GH):
    return hermgauss(n)


def gh_phi2(var: float, activation: str) -> float:
    if var <= 0.0:
        return 0.0
    xs, ws = _hermgauss()
    u = np.sqrt(2.0 * var) * xs
    if activation == "softplus":
        y = np.logaddexp(0.0, SOFTPLUS_BETA * (u + SOFTPLUS_BIAS)) / SOFTPLUS_BETA
        mu = float(np.sum(ws * y) / np.sqrt(np.pi))
        return float(np.sum(ws * (y - mu) ** 2) / np.sqrt(np.pi))
    return float(np.sum(ws * phi(u, activation) ** 2) / np.sqrt(np.pi))


def gh_phi_phi(a: float, b: float, c: float, activation: str) -> float:
    if a <= 0.0 or b <= 0.0:
        return 0.0
    rho = float(np.clip(c / np.sqrt(a * b), -1.0, 1.0))
    rho_perp = np.sqrt(max(1.0 - rho * rho, 0.0))
    xs, ws = _hermgauss()
    x = np.sqrt(2.0) * xs
    xi1 = x[:, None]
    xi2 = x[None, :]
    weight = (ws[:, None] * ws[None, :]) / np.pi
    u = np.sqrt(a) * xi1
    v = np.sqrt(b) * (rho * xi1 + rho_perp * xi2)
    if activation == "softplus":
        yu = np.logaddexp(0.0, SOFTPLUS_BETA * (u + SOFTPLUS_BIAS)) / SOFTPLUS_BETA
        yv = np.logaddexp(0.0, SOFTPLUS_BETA * (v + SOFTPLUS_BIAS)) / SOFTPLUS_BETA
        mu_u = float(np.sum(weight * yu))
        mu_v = float(np.sum(weight * yv))
        return float(np.sum(weight * (yu - mu_u) * (yv - mu_v)))
    return float(np.sum(weight * phi(u, activation) * phi(v, activation)))


def arc_manifold(d_input: int, n_theta: int, rng: np.random.Generator):
    x = rng.normal(size=d_input)
    x /= np.linalg.norm(x)
    y = rng.normal(size=d_input)
    y -= x * (x @ y)
    y /= np.linalg.norm(y)
    theta = np.linspace(0.0, THETA_MAX, n_theta)
    manifold = np.array([np.cos(t) * x + np.sin(t) * y for t in theta])
    return theta, manifold


def sparse_layer(h: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n_points, n_prev = h.shape
    picks = rng.integers(0, n_prev, size=(WIDTH, K))
    weights = rng.normal(0.0, SIGMA_W / np.sqrt(K), size=(WIDTH, K))
    bias = rng.normal(0.0, SIGMA_B, size=WIDTH)
    z = np.empty((n_points, WIDTH), dtype=np.float64)
    for j in range(WIDTH):
        z[:, j] = (h[:, picks[j]] * weights[j]).sum(axis=1) + bias[j]
    return z


def simulate_network(manifold: np.ndarray, activation: str, rng: np.random.Generator):
    h = manifold.copy()
    selected = {}
    for layer in range(1, DEPTH_MAX + 1):
        z = sparse_layer(h, rng)
        if layer in LAYERS_PLOT:
            selected[layer] = z
        h = phi(z, activation)
    return selected


def preactivation_variances(depth: int, q0: float, activation: str) -> np.ndarray:
    variances = [SIGMA_W**2 * q0 + SIGMA_B**2]
    for _ in range(1, depth):
        variances.append(SIGMA_W**2 * gh_phi2(variances[-1], activation) + SIGMA_B**2)
    return np.array(variances, dtype=np.float64)


def nngp_rho(delta_theta: np.ndarray, target_layer: int, variances: np.ndarray, activation: str) -> np.ndarray:
    out = np.empty_like(delta_theta, dtype=np.float64)
    for idx, delta in np.ndenumerate(delta_theta):
        rho = float(np.cos(delta))
        cov_xy = rho * variances[0]
        for ell in range(1, target_layer):
            a = variances[ell - 1]
            cov_xy = SIGMA_W**2 * gh_phi_phi(a, a, cov_xy, activation) + SIGMA_B**2
            rho = cov_xy / variances[ell]
        out[idx] = rho
    return out


def gp_covariance(theta: np.ndarray, layer: int, variances: np.ndarray, activation: str) -> np.ndarray:
    step = float(theta[1] - theta[0])
    lag = np.abs(np.subtract.outer(np.arange(len(theta)), np.arange(len(theta))))
    rho_lag = nngp_rho(step * np.arange(len(theta)), layer, variances, activation)
    cov = variances[layer - 1] * rho_lag[lag]
    cov = 0.5 * (cov + cov.T)
    evals, evecs = np.linalg.eigh(cov)
    evals = np.clip(evals, 1e-10, None)
    return (evecs * evals) @ evecs.T


def sample_gp(theta: np.ndarray, layer: int, variances: np.ndarray, activation: str, rng: np.random.Generator):
    cov = gp_covariance(theta, layer, variances, activation)
    return rng.multivariate_normal(
        mean=np.zeros(len(theta)),
        cov=cov,
        size=N_EXAMPLES,
        check_valid="ignore",
    )


def choose_network_examples(z: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    neuron_idx = rng.choice(z.shape[1], size=N_EXAMPLES, replace=False)
    return z[:, neuron_idx].T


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


def draw_stacked_curves(ax, theta: np.ndarray, curves_by_layer: dict[int, np.ndarray], colors) -> None:
    offsets = {layer: i * 3.2 for i, layer in enumerate(reversed(LAYERS_PLOT))}
    for layer in LAYERS_PLOT:
        offset = offsets[layer]
        for curve, color in zip(curves_by_layer[layer], colors):
            ax.plot(theta, curve + offset, color=color, lw=1.3)
        ax.text(theta[-1] + 0.03, offset, f"L={layer}", va="center", fontsize=7)
    ax.axvline(theta[0], color="0.85", lw=0.6)
    ax.set_xlim(theta[0], theta[-1] + 0.22)
    ax.set_yticks([])
    sns.despine(ax=ax)


def main() -> None:
    sns.set_style("white")
    rng = np.random.default_rng(RNG_SEED)
    theta, manifold = arc_manifold(D_INPUT, N_THETA, rng)
    q0 = float(np.mean(manifold * manifold))

    fig, axes = plt.subplots(
        len(ACTIVATIONS),
        4,
        figsize=(13.5, 9.6),
        sharex=False,
        constrained_layout=True,
    )
    colors = plt.cm.viridis(np.linspace(0.15, 0.85, N_EXAMPLES))
    column_titles = (
        "GP preactivation",
        "GP after nonlinearity",
        "Network preactivation",
        "Network after nonlinearity",
    )

    for row, activation in enumerate(ACTIVATIONS):
        act_rng = np.random.default_rng(RNG_SEED + 1000 * row)
        variances = preactivation_variances(DEPTH_MAX, q0, activation)
        network_preactivations = simulate_network(manifold, activation, act_rng)
        gp_pre = {
            layer: sample_gp(theta, layer, variances, activation, act_rng)
            for layer in LAYERS_PLOT
        }
        net_pre = {
            layer: choose_network_examples(network_preactivations[layer], act_rng)
            for layer in LAYERS_PLOT
        }

        panels = (
            stacked_curves(gp_pre),
            stacked_curves(gp_pre, transform=lambda z, act=activation: phi(z, act)),
            stacked_curves(net_pre),
            stacked_curves(net_pre, transform=lambda z, act=activation: phi(z, act)),
        )
        for col, curves_by_layer in enumerate(panels):
            ax = axes[row, col]
            draw_stacked_curves(ax, theta, curves_by_layer, colors)
            if row == 0:
                ax.set_title(column_titles[col])
            if col == 0:
                ax.set_ylabel(ACTIVATION_LABELS[activation])

    for ax in axes[-1, :]:
        ax.set_xlabel(r"Input coordinate $\theta$")

    fig.suptitle(
        "Preactivation fields sampled from mean-field GP kernels vs random-network neurons",
        fontsize=12,
    )

    os.makedirs(OVERLEAF_DIR, exist_ok=True)
    fig.savefig(f"{OUT_STEM}.png", dpi=200, bbox_inches="tight")
    fig.savefig(f"{OUT_STEM}.pdf", bbox_inches="tight")
    print(f"saved {OUT_STEM}.png")
    print(f"saved {OUT_STEM}.pdf")


if __name__ == "__main__":
    main()

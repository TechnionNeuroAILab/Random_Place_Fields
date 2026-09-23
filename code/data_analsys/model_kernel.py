"""NNGP kernels and GP rate-map samples for matching CA1 statistics.

Hidden-layer transfer functions follow Fig. 3 (tanh, erf, ReLU, softplus).
Firing rates use the paper's soft threshold of preactivations, so sampled maps
can be scored with the same field detector as the data.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.special import erf as scipy_erf

try:
    from load_data import RateMaps
except ImportError:
    from .load_data import RateMaps

ERF_GAMMA = 1.0
RELU_BIAS = -0.15
SOFTPLUS_BETA = 5.0
SOFTPLUS_BIAS = -0.25
Q0 = 1.0


@lru_cache(maxsize=8)
def _gh_nodes(n_gh: int):
    return hermgauss(n_gh)


def phi(x: np.ndarray, activation: str) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if activation == "tanh":
        return np.tanh(x)
    if activation == "erf":
        return scipy_erf(ERF_GAMMA * x)
    if activation == "relu":
        return np.maximum(x + RELU_BIAS, 0.0)
    if activation == "softplus":
        y = np.logaddexp(0.0, SOFTPLUS_BETA * (x + SOFTPLUS_BIAS)) / SOFTPLUS_BETA
        return y - np.mean(y)
    raise ValueError(f"unknown activation: {activation}")


def gh_phi2(var: float, activation: str, n_gh: int = 32) -> float:
    if var <= 0.0:
        return 0.0
    xs, ws = _gh_nodes(n_gh)
    u = np.sqrt(2.0 * var) * xs
    if activation == "softplus":
        y = np.logaddexp(0.0, SOFTPLUS_BETA * (u + SOFTPLUS_BIAS)) / SOFTPLUS_BETA
        mu = float(np.sum(ws * y) / np.sqrt(np.pi))
        return float(np.sum(ws * (y - mu) ** 2) / np.sqrt(np.pi))
    return float(np.sum(ws * phi(u, activation) ** 2) / np.sqrt(np.pi))


def gh_phi_phi(a: float, b: float, c: float, activation: str, n_gh: int = 32) -> float:
    if a <= 0.0 or b <= 0.0:
        return 0.0
    rho = float(np.clip(c / np.sqrt(a * b), -1.0, 1.0))
    perp = np.sqrt(max(1.0 - rho * rho, 0.0))
    xs, ws = _gh_nodes(n_gh)
    xi = np.sqrt(2.0) * xs
    weight = (ws[:, None] * ws[None, :]) / np.pi
    u = np.sqrt(a) * xi[:, None]
    v = np.sqrt(b) * (rho * xi[:, None] + perp * xi[None, :])
    if activation == "softplus":
        yu = np.logaddexp(0.0, SOFTPLUS_BETA * (u + SOFTPLUS_BIAS)) / SOFTPLUS_BETA
        yv = np.logaddexp(0.0, SOFTPLUS_BETA * (v + SOFTPLUS_BIAS)) / SOFTPLUS_BETA
        mu_u = float(np.sum(weight * yu))
        mu_v = float(np.sum(weight * yv))
        return float(np.sum(weight * (yu - mu_u) * (yv - mu_v)))
    return float(np.sum(weight * phi(u, activation) * phi(v, activation)))


def var_sequence(
    depth: int,
    gain: float,
    sigma_b: float,
    activation: str,
    q0: float = Q0,
    n_gh: int = 32,
) -> np.ndarray:
    """Preactivation variance at layers 1..depth."""
    q = gain**2 * q0 + sigma_b**2
    out = [q]
    for _ in range(1, depth):
        q = gain**2 * gh_phi2(q, activation, n_gh=n_gh) + sigma_b**2
        out.append(q)
    return np.asarray(out, dtype=float)


def rho_lookup_table(
    layer: int,
    gain: float,
    sigma_b: float,
    activation: str,
    q0: float = Q0,
    n_rho: int = 121,
    n_gh: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Map input correlation ρ_0 ∈ [-1, 1] to layer-`layer` preactivation correlation."""
    if layer < 1:
        raise ValueError("layer must be >= 1")
    qs = var_sequence(layer, gain, sigma_b, activation, q0=q0, n_gh=n_gh)
    rho0 = np.linspace(-1.0, 1.0, n_rho)
    rho_l = np.empty(n_rho, dtype=float)
    for i, r0 in enumerate(rho0):
        sxy = gain**2 * q0 * float(r0) + sigma_b**2
        for ell in range(1, layer):
            sxy = gain**2 * gh_phi_phi(qs[ell - 1], qs[ell - 1], sxy, activation, n_gh=n_gh)
            sxy += sigma_b**2
        denom = qs[layer - 1]
        rho_l[i] = sxy / denom if denom > 1e-18 else 0.0
    return rho0, np.clip(rho_l, -1.0, 1.0)


def input_correlation(dx: np.ndarray, length_m: float, mode: str, scale: float) -> np.ndarray:
    """Pairwise input correlation for a linear track.

    ``arc``: paper-style circular arc; ``scale`` is the angular span θ_max.
    ``rbf``: local sensory kernel; ``scale`` is the input length R in meters.
    """
    dx = np.asarray(dx, dtype=float)
    if mode == "arc":
        span = max(float(length_m), 1e-9)
        return np.cos(np.clip((dx / span) * float(scale), 0.0, np.pi))
    if mode == "rbf":
        r = max(float(scale), 1e-9)
        return np.exp(-0.5 * (dx / r) ** 2)
    raise ValueError(f"unknown input mode: {mode}")


def layer_correlation(rho0: np.ndarray, rho0_grid: np.ndarray, rho_l_grid: np.ndarray) -> np.ndarray:
    return np.interp(np.clip(rho0, -1.0, 1.0), rho0_grid, rho_l_grid)


def covariance_factor(corr: np.ndarray, variance: float) -> np.ndarray:
    """Return A such that A Aᵀ ≈ q C, for sampling ``A @ N(0, I)``."""
    n = int(corr.shape[0])
    cov = np.asarray(corr, dtype=float) * float(variance)
    cov = 0.5 * (cov + cov.T)
    diag = np.diag(cov).copy()
    cov[np.diag_indices(n)] = np.maximum(diag, 1e-10 * max(variance, 1e-12))
    evals, evecs = np.linalg.eigh(cov)
    evals = np.clip(evals, 0.0, None)
    if float(np.max(evals)) <= 1e-18:
        return np.zeros((n, n), dtype=float)
    return evecs * np.sqrt(evals)


def sample_from_factor(
    factor: np.ndarray,
    n_neurons: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Zero-mean GP samples, shape (n_pos, n_neurons)."""
    n = int(factor.shape[0])
    if n == 0 or factor.size == 0:
        return np.zeros((n, n_neurons), dtype=float)
    return factor @ rng.standard_normal((factor.shape[1], n_neurons))


def sample_preactivations(
    x: np.ndarray,
    corr: np.ndarray,
    variance: float,
    n_neurons: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Zero-mean GP samples, shape (n_pos, n_neurons)."""
    del x
    return sample_from_factor(covariance_factor(corr, variance), n_neurons, rng)


def soft_rate(preact: np.ndarray, gain: float, eta: float, beta: float) -> np.ndarray:
    """Paper rate map: (1/β) log(1 + exp(β (x/g − η)))."""
    g = max(float(gain), 1e-9)
    return np.logaddexp(0.0, float(beta) * (preact / g - float(eta))) / float(beta)


def rate_maps_from_preact(
    x: np.ndarray,
    preact: np.ndarray,
    length_m: float,
    gain: float,
    eta: float,
    beta: float,
) -> RateMaps:
    rates = soft_rate(preact, gain, eta, beta).T
    n_maps = rates.shape[0]
    return RateMaps(
        length_m=float(length_m),
        path="nngp",
        x=np.asarray(x, dtype=float),
        rates=np.asarray(rates, dtype=float),
        cell_id=np.arange(n_maps),
        direction=np.zeros(n_maps, dtype=int),
        source_name="nngp_gp",
    )

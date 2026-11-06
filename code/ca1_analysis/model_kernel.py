"""Building blocks of the network model fitted in Fig. 3.

Input correlation along the track, sampling of correlated inputs, the hidden
nonlinearities and the firing rate of a recorded unit.
"""

from __future__ import annotations

import numpy as np
from scipy.special import erf

try:
    from load_data import RateMaps
except ImportError:
    from .load_data import RateMaps

RELU_BIAS = -0.15
SOFTPLUS_BETA = 5.0
SOFTPLUS_BIAS = -0.25


def phi(x: np.ndarray, activation: str) -> np.ndarray:
    """Hidden-layer nonlinearity."""
    x = np.asarray(x, dtype=float)
    if activation == "tanh":
        return np.tanh(x)
    if activation == "erf":
        return erf(x)
    if activation == "relu":
        return np.maximum(x + RELU_BIAS, 0.0)
    if activation == "softplus":
        y = np.logaddexp(0.0, SOFTPLUS_BETA * (x + SOFTPLUS_BIAS)) / SOFTPLUS_BETA
        return y - np.mean(y)
    raise ValueError(f"unknown activation: {activation}")


def input_correlation(dx: np.ndarray, length_m: float, mode: str, scale: float) -> np.ndarray:
    """Correlation of the inputs at two positions a distance ``dx`` apart.

    ``rbf``: exp(-dx^2 / 2R^2) with sensory length scale R = ``scale`` (m).
    ``arc``: cos(scale * dx / L), inputs on an arc of angular span ``scale``.
    """
    dx = np.asarray(dx, dtype=float)
    if mode == "arc":
        span = max(float(length_m), 1e-9)
        return np.cos(np.clip((dx / span) * float(scale), 0.0, np.pi))
    if mode == "rbf":
        r = max(float(scale), 1e-9)
        return np.exp(-0.5 * (dx / r) ** 2)
    raise ValueError(f"unknown input mode: {mode}")


def covariance_factor(corr: np.ndarray, variance: float) -> np.ndarray:
    """A with A A^T = variance * corr, from the eigendecomposition (negative eigenvalues set to 0)."""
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


def sample_from_factor(factor: np.ndarray, n_samples: int, rng: np.random.Generator) -> np.ndarray:
    """Zero-mean Gaussian samples with covariance factor @ factor.T, shape (n_positions, n_samples)."""
    n = int(factor.shape[0])
    if n == 0 or factor.size == 0:
        return np.zeros((n, n_samples), dtype=float)
    return factor @ rng.standard_normal((factor.shape[1], n_samples))


def soft_rate(preact: np.ndarray, gain: float, eta: float, beta: float) -> np.ndarray:
    """Firing rate (1/beta) log(1 + exp(beta (x/g - eta))) of a unit with preactivation x."""
    g = max(float(gain), 1e-9)
    return np.logaddexp(0.0, float(beta) * (preact / g - float(eta))) / float(beta)


def rate_maps_from_preact(x: np.ndarray, preact: np.ndarray, length_m: float,
                          gain: float, eta: float, beta: float) -> RateMaps:
    """RateMaps of the recorded units, from their preactivations (positions x units)."""
    rates = soft_rate(preact, gain, eta, beta).T
    n_maps = rates.shape[0]
    return RateMaps(length_m=float(length_m), path="model", x=np.asarray(x, dtype=float),
                    rates=np.asarray(rates, dtype=float), cell_id=np.arange(n_maps),
                    direction=np.zeros(n_maps, dtype=int))

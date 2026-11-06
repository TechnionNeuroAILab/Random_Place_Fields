"""
Theory and simulation kernels for correlation propagation and place-field figures.

For publication figure generation (Fig. 3 and supplementary theory panels), prefer:
    python code/main_theory.py --target all
"""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from numpy.polynomial.hermite import hermgauss
from scipy.special import erf
import os
import sys
from functools import lru_cache
import argparse
from dataclasses import dataclass
from typing import Optional, Tuple


# ============================================================
# Utilities: inputs
# ============================================================
def make_correlated_inputs(d: int, rho: float, rng: np.random.Generator, normalize_to_sqrt_d: bool = True):
    """
    Create two d-dimensional Gaussian inputs with coordinate-wise correlation approx rho.
    If normalize_to_sqrt_d=True, rescale so ||x|| ~ ||y|| ~ sqrt(d), which is convenient for mean-field scaling.
    """
    x = rng.normal(size=d)
    eps = rng.normal(size=d)
    y = rho * x + np.sqrt(max(1.0 - rho**2, 0.0)) * eps

    if normalize_to_sqrt_d:
        x = x / (np.linalg.norm(x) + 1e-12) * np.sqrt(d)
        y = y / (np.linalg.norm(y) + 1e-12) * np.sqrt(d)
    return x.astype(np.float64), y.astype(np.float64)


# ============================================================
# Gaussian-theory (large fan-in) recursion for tanh via Gauss–Hermite
# ============================================================
@lru_cache(maxsize=None)
def _hermgauss_cached(n_gh: int):
    """Cache Gauss–Hermite nodes/weights to avoid recomputation in sweeps."""
    return hermgauss(n_gh)


def gh_expect_tanh_sq(var: float, n_gh: int = 50) -> float:
    """
    E[tanh(U)^2] where U ~ N(0, var), computed by Gauss–Hermite quadrature.
    """
    if var <= 0.0:
        return 0.0
    xs, ws = _hermgauss_cached(n_gh)
    # For Z~N(0,1): E[f(Z)] = 1/sqrt(pi) * sum_i w_i f(sqrt(2) x_i)
    # Here U = sqrt(var) Z
    U = np.sqrt(2.0 * var) * xs
    return float(np.sum(ws * np.tanh(U)**2) / np.sqrt(np.pi))


def gh_expect_tanh_tanh(a: float, b: float, c: float, n_gh: int = 40) -> float:
    """
    E[tanh(U) tanh(V)] where (U,V) is zero-mean Gaussian with cov [[a,c],[c,b]].
    Uses representation with independent standard normals and 2D Gauss–Hermite.
    """
    if a <= 0.0 or b <= 0.0:
        return 0.0

    rho = c / np.sqrt(a * b)
    rho = float(np.clip(rho, -1.0, 1.0))
    s = np.sqrt(max(1.0 - rho * rho, 0.0))

    xs, ws = _hermgauss_cached(n_gh)
    X = np.sqrt(2.0) * xs
    W = ws

    xi1 = X[:, None]
    xi2 = X[None, :]
    weight = (W[:, None] * W[None, :]) / np.pi

    U = np.sqrt(a) * xi1
    V = np.sqrt(b) * (rho * xi1 + s * xi2)

    return float(np.sum(weight * np.tanh(U) * np.tanh(V)))


# ============================================================
# Erf activation kernel functions (closed-form)
# ============================================================
def erf_kernel_closed_form(a: float, b: float, c: float, gamma: float) -> float:
    """
    Closed-form kernel for erf activation: E[erf(γU) erf(γV)] where (U,V) ~ N(0,Σ).
    
    Uses the arcsine formula from Williams (1996):
    E[erf(γU) erf(γV)] = (2/π) * arcsin(2γ²c / sqrt((1+2γ²a)(1+2γ²b)))
    
    Parameters:
        a, b: Variances (diagonal elements of covariance matrix)
        c: Covariance (off-diagonal element)
        gamma: Scale parameter for erf activation
    """
    if a <= 0.0 or b <= 0.0:
        return 0.0
    
    # Clip correlation to valid range
    rho = c / np.sqrt(a * b)
    rho = float(np.clip(rho, -1.0, 1.0))
    c = rho * np.sqrt(a * b)
    
    denominator = np.sqrt((1.0 + 2.0 * gamma**2 * a) * (1.0 + 2.0 * gamma**2 * b))
    numerator = 2.0 * gamma**2 * c
    
    # Clip to valid range for arcsin
    arg = numerator / denominator
    arg = float(np.clip(arg, -1.0, 1.0))
    
    return (2.0 / np.pi) * np.arcsin(arg)


def theory_large_fanin_erf(x: np.ndarray,
                           y: np.ndarray,
                           depth: int,
                           sigma_w: float,
                           sigma_b: float,
                           gamma: float,
                           n_gh: int = 40):
    """
    Large-fan-in (Gaussian) theory for preactivation covariances with erf activation.
    
    Similar to theory_large_fanin_tanh but uses closed-form erf kernel.
    
    Returns arrays of length=depth for layers 1..depth (preactivations).
    """
    qx0 = float(np.mean(x * x))
    qy0 = float(np.mean(y * y))
    r0 = float(np.mean(x * y))
    
    Sig_xx = sigma_w**2 * qx0 + sigma_b**2
    Sig_yy = sigma_w**2 * qy0 + sigma_b**2
    Sig_xy = sigma_w**2 * r0  + sigma_b**2
    
    Sigma_xx = [Sig_xx]
    Sigma_yy = [Sig_yy]
    Sigma_xy = [Sig_xy]
    corr = [Sig_xy / np.sqrt(Sig_xx * Sig_yy)]
    
    for _ in range(1, depth):
        # Use closed-form erf kernel
        # For diagonal: E[erf(γU)²] where U ~ N(0, a), so a=b=a, c=a (correlation=1)
        K_xx = erf_kernel_closed_form(Sig_xx, Sig_xx, Sig_xx, gamma)
        K_yy = erf_kernel_closed_form(Sig_yy, Sig_yy, Sig_yy, gamma)
        # For off-diagonal: E[erf(γU) erf(γV)] where (U,V) ~ N(0, [[a,c],[c,b]])
        K_xy = erf_kernel_closed_form(Sig_xx, Sig_yy, Sig_xy, gamma)
        
        Sig_xx = sigma_w**2 * K_xx + sigma_b**2
        Sig_yy = sigma_w**2 * K_yy + sigma_b**2
        Sig_xy = sigma_w**2 * K_xy + sigma_b**2
        
        Sigma_xx.append(Sig_xx)
        Sigma_yy.append(Sig_yy)
        Sigma_xy.append(Sig_xy)
        corr.append(Sig_xy / np.sqrt(Sig_xx * Sig_yy))
    
    return {
        "Sigma_xx": np.array(Sigma_xx),
        "Sigma_yy": np.array(Sigma_yy),
        "Sigma_xy": np.array(Sigma_xy),
        "corr": np.array(corr),
    }


def theory_large_fanin_tanh(x: np.ndarray,
                            y: np.ndarray,
                            depth: int,
                            sigma_w: float,
                            sigma_b: float,
                            n_gh: int = 40):
    """
    Large-fan-in (Gaussian) theory for preactivation covariances across layers.

    Scaling assumed:
      W_ij ~ N(0, sigma_w^2 / K) with K large (or in FC case sigma_w^2 / Nprev),
      and we use the standard 1/N scaling at layer 0:
        qx0 = mean(x^2), r0 = mean(x*y)

    Returns arrays of length=depth for layers 1..depth (preactivations).
    """
    qx0 = float(np.mean(x * x))
    qy0 = float(np.mean(y * y))
    r0 = float(np.mean(x * y))

    Sig_xx = sigma_w**2 * qx0 + sigma_b**2
    Sig_yy = sigma_w**2 * qy0 + sigma_b**2
    Sig_xy = sigma_w**2 * r0  + sigma_b**2

    Sigma_xx = [Sig_xx]
    Sigma_yy = [Sig_yy]
    Sigma_xy = [Sig_xy]
    corr = [Sig_xy / np.sqrt(Sig_xx * Sig_yy)]

    for _ in range(1, depth):
        K_xx = gh_expect_tanh_sq(Sig_xx, n_gh=n_gh)
        K_yy = gh_expect_tanh_sq(Sig_yy, n_gh=n_gh)
        K_xy = gh_expect_tanh_tanh(Sig_xx, Sig_yy, Sig_xy, n_gh=n_gh)

        Sig_xx = sigma_w**2 * K_xx + sigma_b**2
        Sig_yy = sigma_w**2 * K_yy + sigma_b**2
        Sig_xy = sigma_w**2 * K_xy + sigma_b**2

        Sigma_xx.append(Sig_xx)
        Sigma_yy.append(Sig_yy)
        Sigma_xy.append(Sig_xy)
        corr.append(Sig_xy / np.sqrt(Sig_xx * Sig_yy))

    return {
        "Sigma_xx": np.array(Sigma_xx),
        "Sigma_yy": np.array(Sigma_yy),
        "Sigma_xy": np.array(Sigma_xy),
        "corr": np.array(corr),
    }


# ============================================================
# Kernel derivative computation functions
# ============================================================
def kernel_derivative_tanh(a: float, b: float, c: float, n_gh: int = 40):
    """
    Compute partial derivatives of C_tanh(a,b,c) = E[tanh(U)tanh(V)].
    
    Returns:
        dC_dc: ∂C/∂c
        dC_da: ∂C/∂a  
        dC_db: ∂C/∂b
    """
    if a <= 0.0 or b <= 0.0:
        return 0.0, 0.0, 0.0
    
    rho = c / np.sqrt(a * b)
    rho = float(np.clip(rho, -1.0, 1.0))
    s = np.sqrt(max(1.0 - rho * rho, 0.0))
    
    xs, ws = _hermgauss_cached(n_gh)
    X = np.sqrt(2.0) * xs
    W = ws
    
    xi1 = X[:, None]
    xi2 = X[None, :]
    weight = (W[:, None] * W[None, :]) / np.pi
    
    U = np.sqrt(a) * xi1
    V = np.sqrt(b) * (rho * xi1 + s * xi2)
    
    tanh_U = np.tanh(U)
    tanh_V = np.tanh(V)
    tanh_prime_U = 1.0 - tanh_U**2
    tanh_prime_V = 1.0 - tanh_V**2
    
    # dC/dc = E[tanh'(U) tanh'(V)]
    dC_dc = float(np.sum(weight * tanh_prime_U * tanh_prime_V))
    
    # dC/da = (1/(2a)) * E[U tanh'(U) tanh(V)]
    dC_da = float(np.sum(weight * U * tanh_prime_U * tanh_V)) / (2.0 * a)
    
    # dC/db = (1/(2b)) * E[tanh(U) V tanh'(V)]
    dC_db = float(np.sum(weight * tanh_U * V * tanh_prime_V)) / (2.0 * b)
    
    return dC_dc, dC_da, dC_db


def kernel_derivative_erf(a: float, b: float, c: float, gamma: float):
    """
    Compute partial derivatives of C_erf(a,b,c;γ) using closed-form expressions.
    
    Returns:
        dC_dc: ∂C/∂c
        dC_da: ∂C/∂a
        dC_db: ∂C/∂b
    """
    if a <= 0.0 or b <= 0.0:
        return 0.0, 0.0, 0.0
    
    rho = c / np.sqrt(a * b)
    rho = float(np.clip(rho, -1.0, 1.0))
    c = rho * np.sqrt(a * b)
    
    denom_sq = (1.0 + 2.0 * gamma**2 * a) * (1.0 + 2.0 * gamma**2 * b) - 4.0 * gamma**4 * c**2
    
    if denom_sq <= 0.0:
        return 0.0, 0.0, 0.0
    
    sqrt_denom = np.sqrt(denom_sq)
    
    # dC/dc = 2γ² / (π * sqrt(denom))
    dC_dc = (2.0 * gamma**2) / (np.pi * sqrt_denom)
    
    # dC/da = -2γ⁴c / (π(1+2γ²a) * sqrt(denom))
    dC_da = -(2.0 * gamma**4 * c) / (np.pi * (1.0 + 2.0 * gamma**2 * a) * sqrt_denom)
    
    # dC/db = -2γ⁴c / (π(1+2γ²b) * sqrt(denom))
    dC_db = -(2.0 * gamma**4 * c) / (np.pi * (1.0 + 2.0 * gamma**2 * b) * sqrt_denom)
    
    return dC_dc, dC_da, dC_db


def correlation_derivative(Sigma_xx: float, Sigma_yy: float, Sigma_xy: float,
                          sigma_w: float, activation='tanh', **kwargs):
    """
    Compute ∂c^(ℓ+1)/∂c^(ℓ) using Proposition from theoretical_notes.tex.
    
    Parameters:
        Sigma_xx, Sigma_yy, Sigma_xy: Current layer covariances
        sigma_w: Weight variance parameter
        activation: 'tanh' or 'erf'
        **kwargs: For erf, pass gamma=...
    
    Returns:
        derivative: ∂c^(ℓ+1)/∂c^(ℓ)
    """
    if activation == 'tanh':
        dC_dc, dC_da, dC_db = kernel_derivative_tanh(Sigma_xx, Sigma_yy, Sigma_xy, n_gh=kwargs.get('n_gh', 40))
    elif activation == 'erf':
        gamma = kwargs.get('gamma', 1.0)
        dC_dc, dC_da, dC_db = kernel_derivative_erf(Sigma_xx, Sigma_yy, Sigma_xy, gamma)
    else:
        raise ValueError(f"Unknown activation: {activation}")
    
    # Compute next layer covariances
    if activation == 'tanh':
        K_xx = gh_expect_tanh_sq(Sigma_xx)
        K_yy = gh_expect_tanh_sq(Sigma_yy)
        K_xy = gh_expect_tanh_tanh(Sigma_xx, Sigma_yy, Sigma_xy)
    else:  # erf
        gamma = kwargs.get('gamma', 1.0)
        K_xx = erf_kernel_closed_form(Sigma_xx, Sigma_xx, Sigma_xx, gamma)
        K_yy = erf_kernel_closed_form(Sigma_yy, Sigma_yy, Sigma_yy, gamma)
        K_xy = erf_kernel_closed_form(Sigma_xx, Sigma_yy, Sigma_xy, gamma)
    
    sigma_b = kwargs.get('sigma_b', 0.1)
    Sigma_xx_next = sigma_w**2 * K_xx + sigma_b**2
    Sigma_yy_next = sigma_w**2 * K_yy + sigma_b**2
    Sigma_xy_next = sigma_w**2 * K_xy + sigma_b**2
    
    c_next = Sigma_xy_next / np.sqrt(Sigma_xx_next * Sigma_yy_next)
    
    # Apply chain rule from Proposition
    sqrt_prod = np.sqrt(Sigma_xx_next * Sigma_yy_next)
    derivative = (sigma_w**2 / sqrt_prod) * (
        dC_dc - (c_next / 2.0) * (dC_da + dC_db)
    )
    
    return derivative


# ============================================================
# Signal and decay metrics for trade-off analysis
# ============================================================
def compute_signal_magnitude(Sigma_xx):
    """
    Compute signal magnitude as sqrt(Sigma_xx).
    
    This measures how well signals propagate through the network.
    Higher values indicate better signal propagation.
    """
    if isinstance(Sigma_xx, (list, np.ndarray)):
        return np.sqrt(np.array(Sigma_xx))
    else:
        return np.sqrt(Sigma_xx)


def compute_decay_rate(corr_profile):
    """
    Compute exponential decay rate from correlation profile.
    
    Fits c(ℓ) ≈ c₀ * exp(-λℓ) and returns decay rate λ.
    Higher λ means faster decay.
    """
    corr_array = np.array(corr_profile)
    layers = np.arange(len(corr_array))
    
    # Avoid log(0) or log(negative)
    corr_abs = np.abs(corr_array)
    corr_abs = np.clip(corr_abs, 1e-6, 1.0)
    
    # Fit exponential: log|c| = log|c₀| - λℓ
    log_corr = np.log(corr_abs)
    
    # Simple linear fit: log_corr = a - λ*layers
    if len(layers) > 1:
        coeffs = np.polyfit(layers, log_corr, 1)
        decay_rate = -coeffs[0]  # Negative slope is decay rate
    else:
        decay_rate = 0.0
    
    return max(decay_rate, 0.0)  # Ensure non-negative


def compute_sweet_spot_metric(final_corr, final_signal, corr_threshold=0.3, signal_threshold=0.5):
    """
    Compute combined metric for sweet spot identification.
    
    Returns:
        quality: Higher is better. Quality = 1 if both thresholds met, else scaled value.
        in_sweet_spot: Boolean indicating if both thresholds are met
    """
    if isinstance(final_corr, (list, np.ndarray)):
        final_corr = np.array(final_corr)
    if isinstance(final_signal, (list, np.ndarray)):
        final_signal = np.array(final_signal)
    
    # Normalize: want low correlation (good decay) and high signal (good propagation)
    corr_score = 1.0 - np.clip(final_corr / corr_threshold, 0.0, 1.0)  # 1 if corr < threshold
    signal_score = np.clip(final_signal / signal_threshold, 0.0, 1.0)  # 1 if signal > threshold
    
    # Combined metric: geometric mean ensures both conditions matter
    quality = np.sqrt(corr_score * signal_score)
    
    # Sweet spot: both thresholds met
    in_sweet_spot = (final_corr < corr_threshold) & (final_signal > signal_threshold)
    
    return quality, in_sweet_spot


# ============================================================
# Correlation map and fixed point analysis
# ============================================================
def correlation_map(c_in, sigma_w, sigma_b, depth, activation='tanh', **kwargs):
    """
    Compute correlation propagation map: c^(ℓ+1) = f(c^(ℓ)).
    
    Parameters:
        c_in: Input correlation (scalar or array)
        sigma_w, sigma_b: Network parameters
        depth: Number of layers to propagate
        activation: 'tanh' or 'erf'
        **kwargs: For erf, pass gamma=...
    
    Returns:
        corr_profile: Array of correlations across layers
    """
    if isinstance(c_in, (list, np.ndarray)):
        c_vals = np.array(c_in)
        single_input = False
    else:
        c_vals = np.array([c_in])
        single_input = True
    
    corr_profile = []
    
    for c_start in c_vals:
        # Start with unit variance inputs (normalized)
        qx0 = 1.0
        qy0 = 1.0
        r0 = c_start  # Initial correlation
        
        Sig_xx = sigma_w**2 * qx0 + sigma_b**2
        Sig_yy = sigma_w**2 * qy0 + sigma_b**2
        Sig_xy = sigma_w**2 * r0 + sigma_b**2
        
        c = Sig_xy / np.sqrt(Sig_xx * Sig_yy)
        profile = [c]
        
        for _ in range(depth - 1):
            if activation == 'tanh':
                K_xx = gh_expect_tanh_sq(Sig_xx)
                K_yy = gh_expect_tanh_sq(Sig_yy)
                K_xy = gh_expect_tanh_tanh(Sig_xx, Sig_yy, Sig_xy)
            else:  # erf
                gamma = kwargs.get('gamma', 1.0)
                K_xx = erf_kernel_closed_form(Sig_xx, Sig_xx, Sig_xx, gamma)
                K_yy = erf_kernel_closed_form(Sig_yy, Sig_yy, Sig_yy, gamma)
                K_xy = erf_kernel_closed_form(Sig_xx, Sig_yy, Sig_xy, gamma)
            
            Sig_xx = sigma_w**2 * K_xx + sigma_b**2
            Sig_yy = sigma_w**2 * K_yy + sigma_b**2
            Sig_xy = sigma_w**2 * K_xy + sigma_b**2
            
            c = Sig_xy / np.sqrt(Sig_xx * Sig_yy)
            profile.append(c)
        
        corr_profile.append(profile)
    
    if single_input:
        return np.array(corr_profile[0])
    else:
        return np.array(corr_profile)


def _sigmaxx_sequence(depth: int, sigma_w: float, sigma_b: float, activation: str, gamma: float = 1.0, n_gh: int = 40):
    """
    Precompute Sigma_xx^{(ell)} for ell=1..depth in the symmetric setting (x and y have same variance),
    starting from q0=1. This depends only on (sigma_w, sigma_b, activation), not on rho0.
    """
    Sig_xx = sigma_w**2 * 1.0 + sigma_b**2
    seq = [Sig_xx]
    for _ in range(1, depth):
        if activation == "tanh":
            K_xx = gh_expect_tanh_sq(Sig_xx, n_gh=n_gh)
        elif activation == "erf":
            K_xx = erf_kernel_closed_form(Sig_xx, Sig_xx, Sig_xx, gamma)
        else:
            raise ValueError(f"Unknown activation: {activation}")
        Sig_xx = sigma_w**2 * K_xx + sigma_b**2
        seq.append(Sig_xx)
    return np.array(seq, dtype=np.float64)


def _rhoL_from_rho0_fast(rho0: float, Sig_xx_seq: np.ndarray, sigma_w: float, sigma_b: float, activation: str, gamma: float = 1.0, n_gh: int = 40):
    """
    Compute rho_L given rho0 using a precomputed Sigma_xx sequence (symmetric case).
    """
    Sig_xy = sigma_w**2 * rho0 + sigma_b**2
    # layer 1 correlation:
    rho = Sig_xy / Sig_xx_seq[0]
    # layers 2..L:
    for ell in range(1, len(Sig_xx_seq)):
        a = Sig_xx_seq[ell - 1]
        if activation == "tanh":
            K_xy = gh_expect_tanh_tanh(a, a, Sig_xy, n_gh=n_gh)
        else:  # erf
            K_xy = erf_kernel_closed_form(a, a, Sig_xy, gamma)
        Sig_xy = sigma_w**2 * K_xy + sigma_b**2
        rho = Sig_xy / Sig_xx_seq[ell]
    return float(rho)


def _signal_at_depth_fast(Sig_xx_seq: np.ndarray):
    """Signal proxy at depth L is sqrt(Sigma_xx^{(L)})."""
    return float(np.sqrt(Sig_xx_seq[-1]))


def find_fixed_points(sigma_w, sigma_b, activation='tanh', **kwargs):
    """
    Find fixed points of correlation map: c* where c* = f(c*).
    
    Uses iterative method to find roots.
    
    Returns:
        fixed_points: List of fixed point values
        stability: List of stability indicators (True if stable/decay)
    """
    # Search over correlation range [-1, 1]
    c_test = np.linspace(-0.99, 0.99, 200)
    
    # Compute one-step map
    c_next = correlation_map(c_test, sigma_w, sigma_b, depth=2, activation=activation, **kwargs)
    c_next = c_next[:, 1] if len(c_next.shape) > 1 else c_next[1]
    
    # Find where c_next ≈ c_test (fixed points)
    diff = np.abs(c_next - c_test)
    fixed_points = []
    stability = []
    
    # Find local minima in difference
    for i in range(1, len(diff) - 1):
        if diff[i] < diff[i-1] and diff[i] < diff[i+1] and diff[i] < 0.01:
            c_fp = c_test[i]
            fixed_points.append(c_fp)
            
            # Check stability: derivative < 1 means stable (decay)
            # Use nearby points to estimate derivative
            if i > 0 and i < len(c_test) - 1:
                dc_dc = (c_next[i+1] - c_next[i-1]) / (c_test[i+1] - c_test[i-1])
                stability.append(abs(dc_dc) < 1.0)
            else:
                stability.append(True)
    
    return fixed_points, stability


def correlation_propagation_profile(rho0, sigma_w, sigma_b, depth, activation='tanh', **kwargs):
    """
    Compute full correlation propagation profile starting from initial correlation rho0.
    
    Returns:
        dict with keys: 'corr', 'Sigma_xx', 'Sigma_yy', 'Sigma_xy', 'signal'
    """
    # Create dummy inputs with desired correlation
    d = 1000  # Dummy dimension
    rng = np.random.default_rng(42)
    x, y = make_correlated_inputs(d, rho0, rng, normalize_to_sqrt_d=True)
    
    if activation == 'tanh':
        result = theory_large_fanin_tanh(x, y, depth, sigma_w, sigma_b)
    else:  # erf
        gamma = kwargs.get('gamma', 1.0)
        result = theory_large_fanin_erf(x, y, depth, sigma_w, sigma_b, gamma)
    
    result['signal'] = compute_signal_magnitude(result['Sigma_xx'])
    return result


# ============================================================
# Network simulation: K-in (approx regular) sparse network, two inputs
# ============================================================
def simulate_K_in_two_inputs(x: np.ndarray,
                             y: np.ndarray,
                             widths: list,
                             K,
                             sigma_w: float,
                             sigma_b: float,
                             rng: np.random.Generator,
                             replace_parents: bool = True):
    """
    Simulate a random sparse network with tanh activation.
    Connectivity: for each neuron, sample K parents from previous layer (with replacement by default).
      - replace_parents=True is much faster and matches the variance calculations in the writeup exactly.
      - replace_parents=False is closer to strict K-in regular but slower.

    Weight scaling:
      w ~ N(0, sigma_w^2 / K), b ~ N(0, sigma_b^2).

    Returns per-layer (preactivation) kernel estimates and auxiliary checks:
      - Sigma_xx, Sigma_yy, Sigma_xy
      - corr
      - mom_act_xx = mean(tanh(z_x)^2), mom_act_xy = mean(tanh(z_x) tanh(z_y)), etc.
      - gamma_var_emp vs gamma_var_pred (the 1/K fluctuation check for conditional covariance)
    """
    L = len(widths)
    if isinstance(K, int):
        K_list = [K] * L
    else:
        if len(K) != L:
            raise ValueError("If K is a list, it must have the same length as widths.")
        K_list = list(K)

    h_x = x.copy()
    h_y = y.copy()

    Sigma_xx, Sigma_yy, Sigma_xy, corr = [], [], [], []
    mom_act_xx, mom_act_yy, mom_act_xy = [], [], []
    gamma_var_emp, gamma_var_pred = [], []

    for ell in range(L):
        N_prev = h_x.shape[0]
        N = widths[ell]
        K_ell = K_list[ell]

        if (not replace_parents) and (K_ell > N_prev):
            raise ValueError(f"K={K_ell} cannot exceed previous width {N_prev} without replacement.")

        # parents: shape (N, K_ell)
        if replace_parents:
            parents = rng.integers(0, N_prev, size=(N, K_ell))
        else:
            # exact per-row sampling without replacement (slower)
            parents = np.empty((N, K_ell), dtype=np.int64)
            for i in range(N):
                parents[i] = rng.choice(N_prev, size=K_ell, replace=False)

        # weights/biases
        W = rng.normal(0.0, sigma_w / np.sqrt(K_ell), size=(N, K_ell))
        b = rng.normal(0.0, sigma_b, size=(N,))

        z_x = (W * h_x[parents]).sum(axis=1) + b
        z_y = (W * h_y[parents]).sum(axis=1) + b

        Sig_xx = float(np.mean(z_x * z_x))
        Sig_yy = float(np.mean(z_y * z_y))
        Sig_xy = float(np.mean(z_x * z_y))
        c = Sig_xy / np.sqrt(Sig_xx * Sig_yy)

        Sigma_xx.append(Sig_xx)
        Sigma_yy.append(Sig_yy)
        Sigma_xy.append(Sig_xy)
        corr.append(c)

        # activation moments at this layer
        h_x_next = np.tanh(z_x)
        h_y_next = np.tanh(z_y)
        mom_act_xx.append(float(np.mean(h_x_next * h_x_next)))
        mom_act_yy.append(float(np.mean(h_y_next * h_y_next)))
        mom_act_xy.append(float(np.mean(h_x_next * h_y_next)))

        # ---- 1/K conditional-covariance fluctuation check ----
        # For neuron i in next layer, the conditional covariance (ensemble over weights) is:
        # gamma_xy_i = sigma_w^2 * (1/K) sum_k [ h_prev_x[parent_k] * h_prev_y[parent_k] ] + sigma_b^2
        AB_samples = h_x[parents] * h_y[parents]  # shape (N, K_ell)
        gamma_xy = sigma_w**2 * np.mean(AB_samples, axis=1) + sigma_b**2

        gamma_var_emp.append(float(np.var(gamma_xy)))

        # Predicted variance (with replacement parent sampling):
        # Var(gamma_xy) = sigma_w^4 / K * (E[A^2 B^2] - E[AB]^2), where A=h_prev_x, B=h_prev_y.
        AB_all = h_x * h_y
        mu_AB = float(np.mean(AB_all))
        nu_AB = float(np.mean((h_x * h_x) * (h_y * h_y)))
        gamma_var_pred.append(float((sigma_w**4 / K_ell) * (nu_AB - mu_AB**2)))

        # update activations
        h_x, h_y = h_x_next, h_y_next

    return {
        "Sigma_xx": np.array(Sigma_xx),
        "Sigma_yy": np.array(Sigma_yy),
        "Sigma_xy": np.array(Sigma_xy),
        "corr": np.array(corr),
        "mom_act_xx": np.array(mom_act_xx),
        "mom_act_yy": np.array(mom_act_yy),
        "mom_act_xy": np.array(mom_act_xy),
        "gamma_var_emp": np.array(gamma_var_emp),
        "gamma_var_pred": np.array(gamma_var_pred),
    }


# ============================================================
# Population dynamics: fixed-K distributional recursion
# ============================================================
def population_dynamics_fixedK(x: np.ndarray,
                               y: np.ndarray,
                               depth: int,
                               K: int,
                               sigma_w: float,
                               sigma_b: float,
                               S: int,
                               rng: np.random.Generator):
    """
    Distributional recursion for the fixed-K regime.

    We approximate P_0 by the empirical coordinate distribution of (x_j, y_j).
    Then:
      - layer 1 uses identity on parents (because h^(0)=x)
      - layers >=2 use tanh on parents

    Returns layerwise (preactivation) covariances and correlations.
    """
    d = x.shape[0]
    idx0 = rng.integers(0, d, size=S)
    Zx = x[idx0].astype(np.float64)
    Zy = y[idx0].astype(np.float64)

    Sigma_xx, Sigma_yy, Sigma_xy, corr = [], [], [], []
    mom_act_xx, mom_act_yy, mom_act_xy = [], [], []

    for ell in range(1, depth + 1):
        phi = (lambda u: u) if ell == 1 else np.tanh

        idx = rng.integers(0, S, size=(S, K))  # parent samples (with replacement)
        A = phi(Zx[idx])
        B = phi(Zy[idx])

        W = rng.normal(0.0, sigma_w / np.sqrt(K), size=(S, K))
        b = rng.normal(0.0, sigma_b, size=(S,))

        Zx = (W * A).sum(axis=1) + b
        Zy = (W * B).sum(axis=1) + b

        Sig_xx = float(np.mean(Zx * Zx))
        Sig_yy = float(np.mean(Zy * Zy))
        Sig_xy = float(np.mean(Zx * Zy))
        c = Sig_xy / np.sqrt(Sig_xx * Sig_yy)

        Sigma_xx.append(Sig_xx)
        Sigma_yy.append(Sig_yy)
        Sigma_xy.append(Sig_xy)
        corr.append(c)

        # activation moments at this layer (after tanh)
        hx = np.tanh(Zx)
        hy = np.tanh(Zy)
        mom_act_xx.append(float(np.mean(hx * hx)))
        mom_act_yy.append(float(np.mean(hy * hy)))
        mom_act_xy.append(float(np.mean(hx * hy)))

    return {
        "Sigma_xx": np.array(Sigma_xx),
        "Sigma_yy": np.array(Sigma_yy),
        "Sigma_xy": np.array(Sigma_xy),
        "corr": np.array(corr),
        "mom_act_xx": np.array(mom_act_xx),
        "mom_act_yy": np.array(mom_act_yy),
        "mom_act_xy": np.array(mom_act_xy),
    }


# ============================================================
# Utility functions for plotting
# ============================================================
def _get_project_root():
    """Project root assumed to be parent directory of this file's directory."""
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _get_figures_dir():
    """
    Always write figures into paper/figures so LaTeX can include them directly.
    """
    return os.path.join(_get_project_root(), "paper", "figures")


def _get_overleaf_dir():
    return os.path.join(_get_project_root(), "overleaf")


def _get_code_rich_dir():
    return os.path.join(_get_project_root(), "code", "code_Rich")


def _import_code_rich():
    """Import nlsh / place_stats from code_Rich (same setup as 2A notebook)."""
    rich_dir = _get_code_rich_dir()
    if rich_dir not in sys.path:
        sys.path.insert(0, rich_dir)
    from nlsh import make_nlsh
    from place_stats import get_widths_gaps
    return make_nlsh, get_widths_gaps


@dataclass(frozen=True)
class Fig3Config:
    """Parameters aligned with Fig. 2 / 2A_place_fields_1d.ipynb."""
    M: int = 36
    N: int = 2000
    g: float = 5.0
    Q: float = 0.1
    sigma_b: float = 0.0
    n_theta: int = 120
    D_max: int = 10
    layers_plot: tuple[int, ...] = (1, 6, 10)
    depth_sweep: tuple[int, ...] = tuple(range(1, 11))
    n_corr_bins: int = 35
    beta_softplus: float = 5.0
    thresh_softplus: float = 1.5
    r_th_field: float = 0.2
    manifold_seed: int = 0
    sim_seed: int = 0


@dataclass(frozen=True)
class StoryConfig:
    # core hyperparameters
    sigma_w: float = 1.2
    sigma_b: float = 0.10
    gamma: float = 1.0

    # correlation deformation depths
    depths: tuple[int, ...] = (3, 7, 30)

    # near/far correlations for place-field separation framing
    rho_near: float = 0.95
    rho_far: float = 0.05
    separation_depths: tuple[int, ...] = (7, 30)

    # grids (keep moderate for runtime)
    rho0_points: int = 200
    rho0_points_phase: int = 60
    sigma_w_points_phase: int = 40
    sigma_w_points_sep: int = 35
    sigma_b_points_sep: int = 25


def _print_cfg(cfg: StoryConfig):
    print("Story config:")
    print(f"  sigma_w={cfg.sigma_w}, sigma_b={cfg.sigma_b}, gamma={cfg.gamma}")
    print(f"  depths={cfg.depths}")
    print(f"  rho_near={cfg.rho_near}, rho_far={cfg.rho_far}, separation_depths={cfg.separation_depths}")


# Colorblind-friendly palette for Fig. 3 (consistent across panels)
FIG3_COLORS = {
    "depth": ("#56B4E9", "#009E73", "#E69F00"),  # L=1, 6, 10
    "ell": "#0072B2",
    "width": "#D55E00",
    "sim": "#0072B2",
    "theory": "#CC79A7",
    "rho": "#0072B2",
    "signal": "#D55E00",
    "accent": "#666666",
}


def set_plot_style():
    """Set consistent matplotlib style for publication quality plots."""
    plt.rcParams['figure.figsize'] = (8, 6)
    plt.rcParams['font.size'] = 11
    plt.rcParams['axes.labelsize'] = 12
    plt.rcParams['axes.titlesize'] = 13
    plt.rcParams['xtick.labelsize'] = 10
    plt.rcParams['ytick.labelsize'] = 10
    plt.rcParams['legend.fontsize'] = 10
    plt.rcParams['figure.dpi'] = 100
    sns.set_style("white")


def _fig3_despine(ax, twin_ax=None):
    """Remove top/right spines; for twin axes keep only the outer y-axis spine."""
    sns.despine(ax=ax)
    if twin_ax is not None:
        sns.despine(ax=twin_ax, left=True)


def _fig3_panel_style(ax, twin_ax=None):
    """Shared spine/legend styling for Fig. 3 panels."""
    _fig3_despine(ax, twin_ax=twin_ax)
    ax.tick_params(axis="both", which="both", length=4, width=0.8)
    if twin_ax is not None:
        twin_ax.tick_params(axis="y", which="both", length=4, width=0.8)


def save_figure(name, dpi=300):
    """Unified save function for PNG and PDF."""
    fig_dir = _get_figures_dir()
    os.makedirs(fig_dir, exist_ok=True)
    plt.savefig(os.path.join(fig_dir, f"{name}.png"), dpi=dpi, bbox_inches='tight')
    plt.savefig(os.path.join(fig_dir, f"{name}.pdf"), bbox_inches='tight')
    plt.close()


def annotate_sweet_spot(ax, x_range, y_range, label="Sweet spot"):
    """Helper to highlight sweet spot regions on plots."""
    ax.axvspan(x_range[0], x_range[1], alpha=0.2, color='green', label=label)
    if len(y_range) == 2:
        ax.axhspan(y_range[0], y_range[1], alpha=0.2, color='green')


# ============================================================
# Plotting functions: Correlation decay and signal propagation
# ============================================================
def plot_correlation_decay_similar_inputs(cfg: StoryConfig = StoryConfig()):
    """
    Reworked Plot: correlation deformation map rho0 -> rho_L.

    This overwrites the previous `correlation_decay_similar_inputs.png/pdf` with a more
    place-cell/receptive-field friendly visualization:
      - x-axis: initial correlation rho0 (nearby inputs -> high rho0; far inputs -> low rho0)
      - y-axis: output correlation rho_L after L layers
      - show L = 3, 7, 30
      - show tanh vs erf in separate rows
    """
    print("  [Plot 1] Generating: Correlation deformation rho0 -> rho_L (L=3,7,30)...")
    set_plot_style()

    sigma_w = cfg.sigma_w
    sigma_b = cfg.sigma_b
    gamma = cfg.gamma
    depths = list(cfg.depths)
    rho0_grid = np.linspace(0.0, 0.999, cfg.rho0_points)

    fig, axes = plt.subplots(2, 3, figsize=(16, 8), sharex=True, sharey=True)

    for row, activation in enumerate(["tanh", "erf"]):
        for col, L in enumerate(depths):
            ax = axes[row, col]
            Sig_xx_seq = _sigmaxx_sequence(L, sigma_w, sigma_b, activation, gamma=gamma)
            ys = np.empty_like(rho0_grid)
            for i, rho0 in enumerate(rho0_grid):
                if (i + 1) % max(1, (len(rho0_grid) // 4)) == 0 and col == 0:
                    print(f"    Progress: {i+1}/{len(rho0_grid)} rho0 points (activation={activation})...")
                ys[i] = _rhoL_from_rho0_fast(rho0, Sig_xx_seq, sigma_w, sigma_b, activation, gamma=gamma)

            ax.plot(rho0_grid, ys, linewidth=2, label=f"L={L}")
            ax.plot([0, 1], [0, 1], "k--", alpha=0.4, linewidth=1, label="identity" if (row == 0 and col == 0) else "")

            ax.set_title(f"{activation}   (L={L})")
            ax.grid(True, alpha=0.3)
            ax.set_xlim([0.0, 1.0])
            ax.set_ylim([-0.05, 1.0])

            if row == 1:
                ax.set_xlabel("Initial correlation rho0")
            if col == 0:
                ax.set_ylabel("Output correlation rho_L")

    plt.suptitle("Correlation deformation through depth: mapping rho0 -> rho_L", y=1.02)
    plt.tight_layout()
    save_figure("correlation_decay_similar_inputs", dpi=200)
    print("    [OK] Saved: correlation_decay_similar_inputs.png/pdf")


def plot_correlation_deformation_phase_diagrams(cfg: StoryConfig = StoryConfig()):
    """
    New: phase diagrams showing correlation deformation as a function of:
      - rho0 (input similarity)
      - sigma_w (weight scale)
    for L=3,7,30 and for tanh vs erf.
    """
    print("  [Plot NEW] Generating: Correlation deformation phase diagrams (rho0 vs sigma_w)...")
    set_plot_style()

    sigma_b = cfg.sigma_b
    gamma = cfg.gamma
    depths = list(cfg.depths)
    sigma_w_grid = np.linspace(0.6, 2.4, cfg.sigma_w_points_phase)
    rho0_grid = np.linspace(0.0, 0.999, cfg.rho0_points_phase)

    fig, axes = plt.subplots(len(depths), 2, figsize=(16, 10), sharex=True, sharey=True)

    for r, L in enumerate(depths):
        for c, activation in enumerate(["tanh", "erf"]):
            ax = axes[r, c]
            Z = np.zeros((len(sigma_w_grid), len(rho0_grid)))
            for i, sigma_w in enumerate(sigma_w_grid):
                if (i + 1) % 10 == 0:
                    print(f"    L={L} activation={activation}: sigma_w {i+1}/{len(sigma_w_grid)}...")
                Sig_xx_seq = _sigmaxx_sequence(L, sigma_w, sigma_b, activation, gamma=gamma)
                for j, rho0 in enumerate(rho0_grid):
                    Z[i, j] = _rhoL_from_rho0_fast(rho0, Sig_xx_seq, sigma_w, sigma_b, activation, gamma=gamma)

            im = ax.imshow(
                Z,
                origin="lower",
                aspect="auto",
                extent=[rho0_grid.min(), rho0_grid.max(), sigma_w_grid.min(), sigma_w_grid.max()],
                vmin=0.0,
                vmax=1.0,
                cmap="viridis",
            )
            ax.set_title(f"L={L}, {activation}: rho_L(rho0, sigma_w)")
            ax.grid(False)
            if r == len(depths) - 1:
                ax.set_xlabel("rho0 (input similarity)")
            if c == 0:
                ax.set_ylabel("sigma_w")

    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.95, label="Output correlation rho_L")
    plt.tight_layout()
    save_figure("correlation_deformation_phase_diagrams", dpi=200)
    print("    [OK] Saved: correlation_deformation_phase_diagrams.png/pdf")


def _signal_at_depth(L: int, sigma_w: float, sigma_b: float, activation: str, gamma: float = 1.0):
    """
    Signal proxy: sqrt(Sigma_xx^{(L)}) starting from q0=1, rho0=1 (same input).
    """
    Sig_xx_seq = _sigmaxx_sequence(L, sigma_w, sigma_b, activation, gamma=gamma)
    return _signal_at_depth_fast(Sig_xx_seq)


def plot_placecell_separation_and_sweetspot(cfg: StoryConfig = StoryConfig()):
    """
    New: place-cell style separation + signal propagation sweet spot.

    We treat:
      - similar inputs: rho_near (e.g. 0.95)
      - dissimilar inputs: rho_far  (e.g. 0.05)
    and compute at depth L:
      - keep = rho_L(rho_near)
      - collapse = rho_L(rho_far)
      - sep = keep - collapse
    Then visualize sep over (sigma_w, sigma_b) and overlay signal contours.
    """
    print("  [Plot NEW] Generating: Place-cell separation and sweet-spot (sep + signal)...")
    set_plot_style()

    gamma = cfg.gamma
    rho_near = cfg.rho_near
    rho_far = cfg.rho_far
    depths = list(cfg.separation_depths)

    sigma_w_grid = np.linspace(0.6, 2.4, cfg.sigma_w_points_sep)
    sigma_b_grid = np.linspace(0.0, 0.2, cfg.sigma_b_points_sep)

    fig, axes = plt.subplots(len(depths), 2, figsize=(16, 9), sharex=True, sharey=True)

    for r, L in enumerate(depths):
        for c, activation in enumerate(["tanh", "erf"]):
            ax = axes[r, c]
            sep = np.zeros((len(sigma_b_grid), len(sigma_w_grid)))
            sig = np.zeros_like(sep)
            for i, sigma_b in enumerate(sigma_b_grid):
                for j, sigma_w in enumerate(sigma_w_grid):
                    Sig_xx_seq = _sigmaxx_sequence(L, sigma_w, sigma_b, activation, gamma=gamma)
                    keep = _rhoL_from_rho0_fast(rho_near, Sig_xx_seq, sigma_w, sigma_b, activation, gamma=gamma)
                    collapse = _rhoL_from_rho0_fast(rho_far, Sig_xx_seq, sigma_w, sigma_b, activation, gamma=gamma)
                    sep[i, j] = keep - collapse
                    sig[i, j] = _signal_at_depth_fast(Sig_xx_seq)

            im = ax.imshow(
                sep,
                origin="lower",
                aspect="auto",
                extent=[sigma_w_grid.min(), sigma_w_grid.max(), sigma_b_grid.min(), sigma_b_grid.max()],
                cmap="magma",
            )
            # Overlay signal contour (propagation threshold)
            ax.contour(
                sigma_w_grid,
                sigma_b_grid,
                sig,
                levels=[0.5, 1.0],
                colors=["cyan", "lime"],
                linewidths=1.5,
            )

            ax.set_title(f"{activation}, L={L}: sep = rho_L({rho_near}) - rho_L({rho_far})")
            ax.set_xlabel("sigma_w")
            ax.set_ylabel("sigma_b")

    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.95, label="Separation (keep - collapse)")
    plt.tight_layout()
    save_figure("placecell_separation_sweetspot", dpi=200)
    print("    [OK] Saved: placecell_separation_sweetspot.png/pdf")


def plot_decay_rate_vs_parameters():
    """
    Plot 2: Parameter dependence of decay rate.
    Show how decay rate depends on sigma_w (tanh) and gamma (erf).
    """
    print("  [Plot 2] Generating: Decay rate vs parameters...")
    set_plot_style()
    
    sigma_b = 0.10
    depth = 8
    rho0 = 0.9  # High initial correlation
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Left panel: tanh - decay rate vs sigma_w
    print("    Computing tanh decay rates...")
    ax = axes[0]
    sigma_w_range = np.linspace(0.5, 2.5, 30)
    decay_rates_tanh = []
    
    for i, sigma_w in enumerate(sigma_w_range):
        if (i + 1) % 10 == 0:
            print(f"      Tanh: {i+1}/{len(sigma_w_range)} points...")
        profile = correlation_propagation_profile(rho0, sigma_w, sigma_b, depth, activation='tanh')
        decay_rate = compute_decay_rate(profile['corr'])
        decay_rates_tanh.append(decay_rate)
    
    ax.plot(sigma_w_range, decay_rates_tanh, 'b-', linewidth=2, label='Tanh')
    ax.set_xlabel('sigma_w')
    ax.set_ylabel('Decay rate λ')
    ax.set_title('Decay rate vs sigma_w (tanh activation)')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    # Right panel: erf - decay rate vs gamma
    print("    Computing erf decay rates...")
    ax = axes[1]
    gamma_range = np.linspace(0.3, 2.0, 30)
    decay_rates_erf = []
    sigma_w_fixed = 1.2
    
    for i, gamma in enumerate(gamma_range):
        if (i + 1) % 10 == 0:
            print(f"      Erf: {i+1}/{len(gamma_range)} points...")
        profile = correlation_propagation_profile(rho0, sigma_w_fixed, sigma_b, depth, activation='erf', gamma=gamma)
        decay_rate = compute_decay_rate(profile['corr'])
        decay_rates_erf.append(decay_rate)
    
    ax.plot(gamma_range, decay_rates_erf, 'r-', linewidth=2, label='Erf')
    ax.set_xlabel('gamma')
    ax.set_ylabel('Decay rate λ')
    ax.set_title(f'Decay rate vs gamma (erf, sigma_w={sigma_w_fixed})')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    plt.tight_layout()
    save_figure('decay_rate_vs_parameters', dpi=150)
    print("    [OK] Saved: decay_rate_vs_parameters.png/pdf")


def plot_signal_vs_decay_tradeoff():
    """
    Plot 3: Signal vs decay trade-off.
    Show competing objectives: low correlation (decay) vs high signal (propagation).
    """
    print("  [Plot 3] Generating: Signal vs decay trade-off...")
    set_plot_style()
    
    sigma_b = 0.10
    depth = 8
    rho0 = 0.9
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Left panel: tanh
    print("    Computing tanh trade-off...")
    ax = axes[0]
    sigma_w_range = np.linspace(0.5, 2.5, 40)
    final_corrs = []
    final_signals = []
    
    for i, sigma_w in enumerate(sigma_w_range):
        if (i + 1) % 10 == 0:
            print(f"      Tanh: {i+1}/{len(sigma_w_range)} points...")
        profile = correlation_propagation_profile(rho0, sigma_w, sigma_b, depth, activation='tanh')
        final_corrs.append(profile['corr'][-1])
        final_signals.append(profile['signal'][-1])
    
    ax2 = ax.twinx()
    line1 = ax.plot(sigma_w_range, final_corrs, 'b-', linewidth=2, label='Final correlation (decay)')
    line2 = ax2.plot(sigma_w_range, final_signals, 'r--', linewidth=2, label='Final signal (propagation)')
    
    # Highlight sweet spot
    sweet_spot_mask = (np.array(final_corrs) < 0.3) & (np.array(final_signals) > 0.5)
    if np.any(sweet_spot_mask):
        sweet_spot_sigma = sigma_w_range[sweet_spot_mask]
        ax.axvspan(sweet_spot_sigma.min(), sweet_spot_sigma.max(), alpha=0.2, color='green', label='Sweet spot')
    
    ax.set_xlabel('sigma_w')
    ax.set_ylabel('Final correlation', color='b')
    ax2.set_ylabel('Final signal magnitude', color='r')
    ax.set_title('Tanh: Trade-off between decay and signal propagation')
    ax.tick_params(axis='y', labelcolor='b')
    ax2.tick_params(axis='y', labelcolor='r')
    ax.grid(True, alpha=0.3)
    
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax.legend(lines, labels, loc='best')
    
    # Right panel: erf
    print("    Computing erf trade-off...")
    ax = axes[1]
    gamma_range = np.linspace(0.3, 2.0, 40)
    final_corrs = []
    final_signals = []
    sigma_w_fixed = 1.2
    
    for i, gamma in enumerate(gamma_range):
        if (i + 1) % 10 == 0:
            print(f"      Erf: {i+1}/{len(gamma_range)} points...")
        profile = correlation_propagation_profile(rho0, sigma_w_fixed, sigma_b, depth, activation='erf', gamma=gamma)
        final_corrs.append(profile['corr'][-1])
        final_signals.append(profile['signal'][-1])
    
    ax2 = ax.twinx()
    line1 = ax.plot(gamma_range, final_corrs, 'b-', linewidth=2, label='Final correlation (decay)')
    line2 = ax2.plot(gamma_range, final_signals, 'r--', linewidth=2, label='Final signal (propagation)')
    
    # Highlight sweet spot
    sweet_spot_mask = (np.array(final_corrs) < 0.3) & (np.array(final_signals) > 0.5)
    if np.any(sweet_spot_mask):
        sweet_spot_gamma = gamma_range[sweet_spot_mask]
        ax.axvspan(sweet_spot_gamma.min(), sweet_spot_gamma.max(), alpha=0.2, color='green', label='Sweet spot')
    
    ax.set_xlabel('gamma')
    ax.set_ylabel('Final correlation', color='b')
    ax2.set_ylabel('Final signal magnitude', color='r')
    ax.set_title(f'Erf: Trade-off (sigma_w={sigma_w_fixed})')
    ax.tick_params(axis='y', labelcolor='b')
    ax2.tick_params(axis='y', labelcolor='r')
    ax.grid(True, alpha=0.3)
    
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax.legend(lines, labels, loc='best')
    
    plt.tight_layout()
    save_figure('signal_vs_decay_tradeoff', dpi=150)
    print("    [OK] Saved: signal_vs_decay_tradeoff.png/pdf")


def plot_decay_propagation_phase_diagram():
    """
    Plot 4: Phase diagram showing sweet spot region in parameter space.
    """
    print("  [Plot 4] Generating: Decay vs propagation phase diagram...")
    set_plot_style()
    
    depth = 8
    rho0 = 0.9
    sigma_w_range = np.linspace(0.5, 2.5, 30)
    sigma_b_range = np.linspace(0.0, 0.2, 20)
    
    print(f"    Computing {len(sigma_b_range)}x{len(sigma_w_range)} = {len(sigma_b_range)*len(sigma_w_range)} parameter combinations...")
    final_corr_grid = np.zeros((len(sigma_b_range), len(sigma_w_range)))
    final_signal_grid = np.zeros((len(sigma_b_range), len(sigma_w_range)))
    
    total = len(sigma_b_range) * len(sigma_w_range)
    count = 0
    for i, sigma_b in enumerate(sigma_b_range):
        for j, sigma_w in enumerate(sigma_w_range):
            count += 1
            if count % 100 == 0:
                print(f"      Progress: {count}/{total} ({100*count/total:.1f}%)...")
            profile = correlation_propagation_profile(rho0, sigma_w, sigma_b, depth, activation='tanh')
            final_corr_grid[i, j] = profile['corr'][-1]
            final_signal_grid[i, j] = profile['signal'][-1]
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Left panel: Final correlation
    ax = axes[0]
    im = ax.contourf(sigma_w_range, sigma_b_range, final_corr_grid, levels=20, cmap='RdYlBu_r')
    ax.contour(sigma_w_range, sigma_b_range, final_corr_grid, levels=[0.3], colors='black', linewidths=2)
    plt.colorbar(im, ax=ax, label='Final correlation')
    ax.set_xlabel('sigma_w')
    ax.set_ylabel('sigma_b')
    ax.set_title('Final correlation (lower = better decay)')
    
    # Right panel: Final signal
    ax = axes[1]
    im = ax.contourf(sigma_w_range, sigma_b_range, final_signal_grid, levels=20, cmap='viridis')
    ax.contour(sigma_w_range, sigma_b_range, final_signal_grid, levels=[0.5], colors='black', linewidths=2)
    plt.colorbar(im, ax=ax, label='Final signal magnitude')
    ax.set_xlabel('sigma_w')
    ax.set_ylabel('sigma_b')
    ax.set_title('Final signal magnitude (higher = better propagation)')
    
    # Overlay sweet spot region on both
    sweet_spot = (final_corr_grid < 0.3) & (final_signal_grid > 0.5)
    for ax in axes:
        X, Y = np.meshgrid(sigma_w_range, sigma_b_range)
        ax.contour(X, Y, sweet_spot.astype(float), levels=[0.5], colors='green', linewidths=3, linestyles='--')
        ax.text(0.02, 0.98, "green dashed: sweet spot", transform=ax.transAxes, va="top", ha="left")
    
    plt.tight_layout()
    save_figure('decay_propagation_phase_diagram', dpi=150)
    print("    [OK] Saved: decay_propagation_phase_diagram.png/pdf")


def plot_correlation_map_decay_regions():
    """
    Plot 5: Correlation map with decay regions marked.
    """
    print("  [Plot 5] Generating: Correlation map with decay regions...")
    set_plot_style()
    
    sigma_b = 0.10
    depth = 2  # Just one step to show the map
    sigma_w_values = [0.8, 1.0, 1.2, 1.5, 2.0]
    
    print(f"    Computing correlation maps for {len(sigma_w_values)} sigma_w values...")
    fig, ax = plt.subplots(figsize=(8, 8))
    
    c_in_range = np.linspace(-0.99, 0.99, 100)
    
    for idx, sigma_w in enumerate(sigma_w_values):
        print(f"      Processing sigma_w={sigma_w} ({idx+1}/{len(sigma_w_values)})...")
        c_out = correlation_map(c_in_range, sigma_w, sigma_b, depth, activation='tanh')
        c_out = c_out[1] if len(c_out.shape) == 0 else c_out[:, 1]
        
        # Compute derivative to determine stability
        print(f"        Computing derivatives for {len(c_in_range)} correlation values...")
        derivatives = []
        for c_in in c_in_range:
            # Approximate derivative using finite difference
            eps = 0.01
            c1 = correlation_map(c_in - eps, sigma_w, sigma_b, depth, activation='tanh')
            c2 = correlation_map(c_in + eps, sigma_w, sigma_b, depth, activation='tanh')
            c1_val = c1[1] if len(c1.shape) == 0 else c1[1]
            c2_val = c2[1] if len(c2.shape) == 0 else c2[1]
            deriv = (c2_val - c1_val) / (2 * eps)
            derivatives.append(deriv)
        
        derivatives = np.array(derivatives)
        
        # Color by stability
        stable_mask = np.abs(derivatives) < 1.0
        ax.plot(c_in_range[stable_mask], c_out[stable_mask], 
               color=plt.cm.viridis(sigma_w / 2.5), linewidth=2, 
               label=f'sigma_w={sigma_w} (stable)' if sigma_w == 1.2 else '')
        ax.plot(c_in_range[~stable_mask], c_out[~stable_mask], 
               color=plt.cm.viridis(sigma_w / 2.5), linewidth=2, linestyle='--',
               label=f'sigma_w={sigma_w} (unstable)' if sigma_w == 1.2 else '')
    
    # Diagonal line (c_out = c_in)
    ax.plot([-1, 1], [-1, 1], 'k--', linewidth=1, alpha=0.5, label='c^(ℓ+1) = c^(ℓ)')
    
    # Find and mark fixed points for sigma_w=1.2
    fp, stability = find_fixed_points(1.2, sigma_b, activation='tanh')
    for fp_val, is_stable in zip(fp, stability):
        ax.plot(fp_val, fp_val, 'ro' if is_stable else 'rs', markersize=10, 
               label='Fixed point (stable)' if is_stable and fp_val == fp[0] else '')
    
    ax.set_xlabel('c^(ℓ)')
    ax.set_ylabel('c^(ℓ+1)')
    ax.set_title('Correlation map: c^(ℓ+1) vs c^(ℓ)')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    ax.set_xlim([-1, 1])
    ax.set_ylim([-1, 1])
    
    plt.tight_layout()
    save_figure('correlation_map_decay_regions', dpi=150)
    print("    [OK] Saved: correlation_map_decay_regions.png/pdf")


def plot_depth_dependent_decay():
    """
    Plot 6: Depth-dependent decay profiles for multiple parameter combinations.
    """
    print("  [Plot 6] Generating: Depth-dependent decay...")
    set_plot_style()
    
    depth = 8
    layers = np.arange(1, depth + 1)
    rho0 = 0.9
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Left panel: Different sigma_w
    print("    Computing tanh profiles...")
    ax = axes[0]
    sigma_b = 0.10
    sigma_w_values = [0.8, 1.0, 1.2, 1.5, 2.0]
    colors = plt.cm.viridis(np.linspace(0, 1, len(sigma_w_values)))
    
    for idx, (sigma_w, color) in enumerate(zip(sigma_w_values, colors)):
        print(f"      Tanh: sigma_w={sigma_w} ({idx+1}/{len(sigma_w_values)})...")
        profile = correlation_propagation_profile(rho0, sigma_w, sigma_b, depth, activation='tanh')
        ax.plot(layers, profile['corr'], '-', linewidth=2, color=color, label=f'sigma_w={sigma_w}')
    
    ax.axhline(0.3, color='gray', linestyle='--', alpha=0.5, label='Decay threshold')
    ax.set_xlabel('Layer')
    ax.set_ylabel('Correlation')
    ax.set_title('Correlation decay: Effect of sigma_w (tanh)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Right panel: Different gamma (erf)
    print("    Computing erf profiles...")
    ax = axes[1]
    sigma_w = 1.2
    gamma_values = [0.5, 0.8, 1.0, 1.5, 2.0]
    colors = plt.cm.plasma(np.linspace(0, 1, len(gamma_values)))
    
    for idx, (gamma, color) in enumerate(zip(gamma_values, colors)):
        print(f"      Erf: gamma={gamma} ({idx+1}/{len(gamma_values)})...")
        profile = correlation_propagation_profile(rho0, sigma_w, sigma_b, depth, activation='erf', gamma=gamma)
        ax.plot(layers, profile['corr'], '-', linewidth=2, color=color, label=f'gamma={gamma}')
    
    ax.axhline(0.3, color='gray', linestyle='--', alpha=0.5, label='Decay threshold')
    ax.set_xlabel('Layer')
    ax.set_ylabel('Correlation')
    ax.set_title(f'Correlation decay: Effect of gamma (erf, sigma_w={sigma_w})')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_figure('depth_dependent_decay', dpi=150)
    print("    [OK] Saved: depth_dependent_decay.png/pdf")


def plot_erf_gamma_tuning():
    """
    Plot 7: Erf gamma tuning for optimal decay.
    """
    print("  [Plot 7] Generating: Erf gamma tuning...")
    set_plot_style()
    
    sigma_w = 1.2
    sigma_b = 0.10
    depth = 8
    rho0 = 0.9
    
    gamma_range = np.linspace(0.3, 2.0, 40)
    print(f"    Computing {len(gamma_range)} gamma values...")
    final_corrs = []
    final_signals = []
    
    for i, gamma in enumerate(gamma_range):
        if (i + 1) % 10 == 0:
            print(f"      Progress: {i+1}/{len(gamma_range)}...")
        profile = correlation_propagation_profile(rho0, sigma_w, sigma_b, depth, activation='erf', gamma=gamma)
        final_corrs.append(profile['corr'][-1])
        final_signals.append(profile['signal'][-1])
    
    # Compare to tanh baseline
    profile_tanh = correlation_propagation_profile(rho0, sigma_w, sigma_b, depth, activation='tanh')
    tanh_corr = profile_tanh['corr'][-1]
    tanh_signal = profile_tanh['signal'][-1]
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Left: Final correlation
    ax = axes[0]
    ax.plot(gamma_range, final_corrs, 'b-', linewidth=2, label='Erf')
    ax.axhline(tanh_corr, color='r', linestyle='--', linewidth=2, label='Tanh baseline')
    
    # Highlight optimal range
    sweet_spot_mask = (np.array(final_corrs) < 0.3) & (np.array(final_signals) > 0.5)
    if np.any(sweet_spot_mask):
        sweet_spot_gamma = gamma_range[sweet_spot_mask]
        ax.axvspan(sweet_spot_gamma.min(), sweet_spot_gamma.max(), alpha=0.2, color='green', label='Sweet spot')
    
    ax.set_xlabel('gamma')
    ax.set_ylabel('Final correlation')
    ax.set_title('Final correlation vs gamma')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Right: Final signal
    ax = axes[1]
    ax.plot(gamma_range, final_signals, 'b-', linewidth=2, label='Erf')
    ax.axhline(tanh_signal, color='r', linestyle='--', linewidth=2, label='Tanh baseline')
    
    if np.any(sweet_spot_mask):
        ax.axvspan(sweet_spot_gamma.min(), sweet_spot_gamma.max(), alpha=0.2, color='green', label='Sweet spot')
    
    ax.set_xlabel('gamma')
    ax.set_ylabel('Final signal magnitude')
    ax.set_title('Final signal vs gamma')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_figure('erf_gamma_tuning', dpi=150)
    print("    [OK] Saved: erf_gamma_tuning.png/pdf")


def plot_decay_rate_heatmap():
    """
    Plot 8: Decay rate heatmap vs sigma_w and initial correlation.
    """
    print("  [Plot 8] Generating: Decay rate heatmap...")
    set_plot_style()
    
    sigma_b = 0.10
    depth = 8
    sigma_w_range = np.linspace(0.5, 2.5, 25)
    rho0_range = np.linspace(0.1, 0.99, 20)
    
    print(f"    Computing {len(rho0_range)}x{len(sigma_w_range)} = {len(rho0_range)*len(sigma_w_range)} parameter combinations...")
    decay_rate_grid = np.zeros((len(rho0_range), len(sigma_w_range)))
    
    total = len(rho0_range) * len(sigma_w_range)
    count = 0
    for i, rho0 in enumerate(rho0_range):
        for j, sigma_w in enumerate(sigma_w_range):
            count += 1
            if count % 100 == 0:
                print(f"      Progress: {count}/{total} ({100*count/total:.1f}%)...")
            profile = correlation_propagation_profile(rho0, sigma_w, sigma_b, depth, activation='tanh')
            decay_rate = compute_decay_rate(profile['corr'])
            decay_rate_grid[i, j] = decay_rate
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    im = ax.contourf(sigma_w_range, rho0_range, decay_rate_grid, levels=20, cmap='viridis')
    ax.contour(sigma_w_range, rho0_range, decay_rate_grid, levels=10, colors='white', alpha=0.3, linewidths=0.5)
    plt.colorbar(im, ax=ax, label='Decay rate λ')
    
    ax.set_xlabel('sigma_w')
    ax.set_ylabel('Initial correlation rho0')
    ax.set_title('Decay rate: Dependence on sigma_w and initial correlation')
    
    plt.tight_layout()
    save_figure('decay_rate_heatmap', dpi=150)
    print("    [OK] Saved: decay_rate_heatmap.png/pdf")


def plot_decay_and_signal_multipanel():
    """
    Plot 9: Multi-panel showing decay and signal together.
    """
    print("  [Plot 9] Generating: Decay and signal multipanel...")
    set_plot_style()
    
    depth = 8
    layers = np.arange(1, depth + 1)
    rho0 = 0.9
    sigma_b = 0.10
    sigma_w_values = [0.8, 1.0, 1.2, 1.5, 2.0]
    colors = plt.cm.viridis(np.linspace(0, 1, len(sigma_w_values)))
    
    print(f"    Computing profiles for {len(sigma_w_values)} sigma_w values...")
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # Top left: Correlation vs depth
    print("    Computing correlation profiles...")
    ax = axes[0, 0]
    for idx, (sigma_w, color) in enumerate(zip(sigma_w_values, colors)):
        if idx == 0:
            print(f"      Processing sigma_w values...")
        profile = correlation_propagation_profile(rho0, sigma_w, sigma_b, depth, activation='tanh')
        ax.plot(layers, profile['corr'], '-', linewidth=2, color=color, label=f'sigma_w={sigma_w}')
    ax.set_xlabel('Layer')
    ax.set_ylabel('Correlation')
    ax.set_title('Correlation vs depth')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Top right: Signal vs depth
    ax = axes[0, 1]
    for sigma_w, color in zip(sigma_w_values, colors):
        profile = correlation_propagation_profile(rho0, sigma_w, sigma_b, depth, activation='tanh')
        ax.plot(layers, profile['signal'], '-', linewidth=2, color=color, label=f'sigma_w={sigma_w}')
    ax.set_xlabel('Layer')
    ax.set_ylabel('Signal magnitude')
    ax.set_title('Signal magnitude vs depth')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Bottom left: Final correlation vs sigma_w
    print("    Computing final correlations vs sigma_w...")
    ax = axes[1, 0]
    sigma_w_range = np.linspace(0.5, 2.5, 40)
    final_corrs = []
    for i, sigma_w in enumerate(sigma_w_range):
        if (i + 1) % 10 == 0:
            print(f"      Progress: {i+1}/{len(sigma_w_range)}...")
        profile = correlation_propagation_profile(rho0, sigma_w, sigma_b, depth, activation='tanh')
        final_corrs.append(profile['corr'][-1])
    
    ax.plot(sigma_w_range, final_corrs, 'b-', linewidth=2)
    ax.axhline(0.3, color='r', linestyle='--', label='Decay threshold')
    
    # Highlight sweet spot
    sweet_spot_mask = (np.array(final_corrs) < 0.3)
    if np.any(sweet_spot_mask):
        sweet_spot_sigma = sigma_w_range[sweet_spot_mask]
        ax.axvspan(sweet_spot_sigma.min(), sweet_spot_sigma.max(), alpha=0.2, color='green', label='Sweet spot')
    
    ax.set_xlabel('sigma_w')
    ax.set_ylabel('Final correlation')
    ax.set_title('Final correlation vs sigma_w')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Bottom right: Final signal vs sigma_w
    print("    Computing final signals vs sigma_w...")
    ax = axes[1, 1]
    final_signals = []
    for i, sigma_w in enumerate(sigma_w_range):
        if (i + 1) % 10 == 0:
            print(f"      Progress: {i+1}/{len(sigma_w_range)}...")
        profile = correlation_propagation_profile(rho0, sigma_w, sigma_b, depth, activation='tanh')
        final_signals.append(profile['signal'][-1])
    
    ax.plot(sigma_w_range, final_signals, 'r-', linewidth=2)
    ax.axhline(0.5, color='b', linestyle='--', label='Signal threshold')
    
    # Highlight sweet spot
    sweet_spot_mask = (np.array(final_signals) > 0.5)
    if np.any(sweet_spot_mask):
        sweet_spot_sigma = sigma_w_range[sweet_spot_mask]
        ax.axvspan(sweet_spot_sigma.min(), sweet_spot_sigma.max(), alpha=0.2, color='green', label='Sweet spot')
    
    ax.set_xlabel('sigma_w')
    ax.set_ylabel('Final signal magnitude')
    ax.set_title('Final signal vs sigma_w')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_figure('decay_and_signal_multipanel', dpi=150)
    print("    [OK] Saved: decay_and_signal_multipanel.png/pdf")


def plot_fixed_point_analysis():
    """
    Plot 10: Fixed point analysis vs parameters.
    """
    print("  [Plot 10] Generating: Fixed point analysis...")
    set_plot_style()
    
    sigma_b = 0.10
    sigma_w_range = np.linspace(0.5, 2.5, 50)
    
    print(f"    Finding fixed points for {len(sigma_w_range)} sigma_w values...")
    fixed_points_list = []
    stability_list = []
    signal_at_fp = []
    
    for i, sigma_w in enumerate(sigma_w_range):
        if (i + 1) % 10 == 0:
            print(f"      Progress: {i+1}/{len(sigma_w_range)}...")
        fp, stability = find_fixed_points(sigma_w, sigma_b, activation='tanh')
        if len(fp) > 0:
            # Take the largest magnitude fixed point
            fp_val = fp[np.argmax(np.abs(fp))]
            fixed_points_list.append(fp_val)
            stability_list.append(stability[np.argmax(np.abs(fp))])
            
            # Compute signal at fixed point (approximate)
            profile = correlation_propagation_profile(fp_val, sigma_w, sigma_b, depth=8, activation='tanh')
            signal_at_fp.append(profile['signal'][-1])
        else:
            fixed_points_list.append(np.nan)
            stability_list.append(False)
            signal_at_fp.append(np.nan)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Left: Fixed point value
    ax = axes[0]
    fp_array = np.array(fixed_points_list)
    stable_mask = np.array(stability_list)
    
    ax.plot(sigma_w_range[stable_mask], fp_array[stable_mask], 'go', markersize=6, label='Stable (decay)')
    ax.plot(sigma_w_range[~stable_mask], fp_array[~stable_mask], 'ro', markersize=6, label='Unstable')
    ax.axhline(0, color='k', linestyle='--', alpha=0.3)
    ax.set_xlabel('sigma_w')
    ax.set_ylabel('Fixed point correlation')
    ax.set_title('Fixed point value vs sigma_w')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Right: Signal at fixed point
    ax = axes[1]
    signal_array = np.array(signal_at_fp)
    ax.plot(sigma_w_range[stable_mask], signal_array[stable_mask], 'g-', linewidth=2, label='Signal at stable FP')
    ax.axhline(0.5, color='r', linestyle='--', label='Signal threshold')
    ax.set_xlabel('sigma_w')
    ax.set_ylabel('Signal magnitude at fixed point')
    ax.set_title('Signal propagation at fixed point')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_figure('fixed_point_analysis', dpi=150)
    print("    [OK] Saved: fixed_point_analysis.png/pdf")


def plot_sweet_spot_visualization():
    """
    Plot 11: Sweet spot visualization in parameter space.
    """
    print("  [Plot 11] Generating: Sweet spot visualization...")
    set_plot_style()
    
    depth = 8
    rho0 = 0.9
    sigma_w_range = np.linspace(0.5, 2.5, 40)
    sigma_b_range = np.linspace(0.0, 0.2, 25)
    
    print(f"    Computing {len(sigma_b_range)}x{len(sigma_w_range)} = {len(sigma_b_range)*len(sigma_w_range)} parameter combinations...")
    quality_grid = np.zeros((len(sigma_b_range), len(sigma_w_range)))
    
    total = len(sigma_b_range) * len(sigma_w_range)
    count = 0
    for i, sigma_b in enumerate(sigma_b_range):
        for j, sigma_w in enumerate(sigma_w_range):
            count += 1
            if count % 200 == 0:
                print(f"      Progress: {count}/{total} ({100*count/total:.1f}%)...")
            profile = correlation_propagation_profile(rho0, sigma_w, sigma_b, depth, activation='tanh')
            final_corr = profile['corr'][-1]
            final_signal = profile['signal'][-1]
            quality, _ = compute_sweet_spot_metric(final_corr, final_signal)
            quality_grid[i, j] = quality
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    X, Y = np.meshgrid(sigma_w_range, sigma_b_range)
    im = ax.contourf(X, Y, quality_grid, levels=20, cmap='RdYlGn')
    ax.contour(X, Y, quality_grid, levels=[0.7, 0.8, 0.9], colors='black', linewidths=1.5, linestyles='--')
    plt.colorbar(im, ax=ax, label='Quality metric')
    
    # Highlight sweet spot region
    sweet_spot = quality_grid > 0.8
    ax.contour(X, Y, sweet_spot.astype(float), levels=[0.5], colors='green', linewidths=3, linestyles='-')
    
    ax.set_xlabel('sigma_w')
    ax.set_ylabel('sigma_b')
    ax.set_title('Sweet spot visualization: Quality metric in parameter space')
    ax.text(0.02, 0.98, "green contour: sweet spot", transform=ax.transAxes, va="top", ha="left")
    
    plt.tight_layout()
    save_figure('sweet_spot_visualization', dpi=150)
    print("    [OK] Saved: sweet_spot_visualization.png/pdf")


# ============================================================
# Figure 3: correlation length and field-width scaling (minimal)
# ============================================================
def make_quarter_circle_inputs(M: int, n: int, rng: np.random.Generator, radius: float = 1.0):
    """Quarter-circle manifold in R^M (matches 2A_place_fields_1d.ipynb)."""
    x = rng.normal(size=M)
    x /= np.linalg.norm(x)
    temp = rng.normal(size=M)
    y = temp - x * (temp @ x)
    y /= np.linalg.norm(y)
    theta = np.linspace(0, np.pi / 2, n, endpoint=False)
    us = radius * np.array([x * np.cos(t) + y * np.sin(t) for t in theta])
    return theta, us


def soft_plus(x: np.ndarray, beta: float) -> np.ndarray:
    return (1.0 / beta) * np.log(1.0 + np.exp(beta * x))


def correlation_vs_delta_theta(
    L: int,
    g: float,
    sigma_b: float = 0.0,
    n_theta: int = 200,
    n_gh: int = 40,
):
    """
    Theory from *input* correlation rho_in = cos(delta_theta) through L layers.
    Returns (delta_theta, rho_in, rhoL).
    """
    delta_theta = np.linspace(0.0, np.pi / 2, n_theta)
    rho_in = np.cos(delta_theta)
    Sig_xx_seq = _sigmaxx_sequence(L, g, sigma_b, activation="tanh")
    rhoL = np.array([
        _rhoL_from_rho0_fast(float(r0), Sig_xx_seq, g, sigma_b, activation="tanh", n_gh=n_gh)
        for r0 in rho_in
    ])
    return delta_theta, rho_in, rhoL


def _rho_propagate_from_layer1(
    rho_at_L1: np.ndarray,
    target_L: int,
    g: float,
    sigma_b: float = 0.0,
    n_gh: int = 40,
    var_seq: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Propagate population correlation from measured layer-1 values to layer target_L.
    rho_at_L1: correlation at preactivation layer 1 (same length as delta_theta grid).
    var_seq: optional length-L array of per-layer preactivation variances from simulation;
             if None, uses the analytic _sigmaxx_sequence.
    """
    if target_L < 1:
        raise ValueError("target_L must be >= 1")
    if target_L == 1:
        return np.asarray(rho_at_L1, dtype=float)

    if var_seq is None:
        var_seq = _sigmaxx_sequence(target_L, g, sigma_b, activation="tanh")
    else:
        var_seq = np.asarray(var_seq, dtype=float)

    out = np.empty_like(rho_at_L1, dtype=float)
    for i, rho1 in enumerate(rho_at_L1):
        Sig_xy = float(rho1) * var_seq[0]
        rho = float(rho1)
        for ell in range(1, target_L):
            a = var_seq[ell - 1]
            K_xy = gh_expect_tanh_tanh(a, a, Sig_xy, n_gh=n_gh)
            Sig_xy = g**2 * K_xy + sigma_b**2
            rho = Sig_xy / var_seq[ell]
        out[i] = rho
    return out


def preactivation_variances_by_layer(xs_all: np.ndarray) -> np.ndarray:
    """Mean population preactivation variance at each layer (1-indexed length D)."""
    return np.array([float(np.mean(xs_all[:, ell, :] ** 2)) for ell in range(xs_all.shape[1])])


def theory_from_measured_layer1(
    delta_theta: np.ndarray,
    rho_layer1: np.ndarray,
    target_L: int,
    g: float,
    sigma_b: float = 0.0,
    n_gh: int = 40,
    var_seq: Optional[np.ndarray] = None,
) -> np.ndarray:
    """NNGP recursion initialized from simulation layer-1 correlation profile."""
    return _rho_propagate_from_layer1(
        rho_layer1, target_L, g, sigma_b, n_gh=n_gh, var_seq=var_seq,
    )


def correlation_length_halfmax(delta_theta: np.ndarray, rhoL: np.ndarray) -> float:
    """Smallest delta_theta with rhoL <= 0.5 (correlation length proxy)."""
    below = np.where(rhoL <= 0.5)[0]
    if len(below) == 0:
        return float(delta_theta[-1])
    return float(delta_theta[below[0]])


def theory_correlation_length_vs_depth(
    depths: tuple[int, ...],
    g: float,
    sigma_b: float = 0.0,
    n_theta: int = 200,
    rho_layer1: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> np.ndarray:
    """Half-max correlation length; if rho_layer1=(d, rho) given, propagate from measured L=1."""
    lengths = []
    if rho_layer1 is not None:
        d1, r1 = rho_layer1
        d_grid = np.linspace(0.0, np.pi / 2, n_theta)
        r1_interp = np.interp(d_grid, d1, r1, left=r1[0], right=r1[-1])
        for L in depths:
            if L == 1:
                rhoL = r1_interp
            else:
                rhoL = theory_from_measured_layer1(d_grid, r1_interp, L, g, sigma_b)
            lengths.append(correlation_length_halfmax(d_grid, rhoL))
    else:
        for L in depths:
            dtheta, _, rhoL = correlation_vs_delta_theta(L, g, sigma_b, n_theta=n_theta)
            lengths.append(correlation_length_halfmax(dtheta, rhoL))
    return np.array(lengths)


def sim_correlation_length_vs_depth(
    rho_by_layer: dict,
    depths: tuple[int, ...],
) -> np.ndarray:
    return np.array([
        correlation_length_halfmax(*rho_by_layer[L])
        for L in depths
    ])


def _population_preactivation_corr_matrix(Z: np.ndarray) -> np.ndarray:
    """Population mean correlation matrix: (1/N) z_i^T z_j normalized."""
    sig = (Z @ Z.T) / Z.shape[1]
    diag = np.sqrt(np.maximum(np.diag(sig), 1e-12))
    return sig / (diag[:, None] * diag[None, :] + 1e-12)


def _binned_mean_corr_vs_delta(
    delta_pairs: np.ndarray,
    rho_pairs: np.ndarray,
    n_bins: int = 40,
    dmax: Optional[float] = None,
):
    """Average pairwise correlations into bins over delta_theta."""
    if dmax is None:
        dmax = float(np.max(delta_pairs))
    bins = np.linspace(0.0, dmax, n_bins + 1)
    centers = 0.5 * (bins[:-1] + bins[1:])
    means = np.full(n_bins, np.nan)
    for b in range(n_bins):
        mask = (delta_pairs >= bins[b]) & (delta_pairs < bins[b + 1])
        if np.any(mask):
            means[b] = float(np.mean(rho_pairs[mask]))
    valid = np.isfinite(means)
    return centers[valid], means[valid]


def _pairwise_delta_rho(theta: np.ndarray, rho_mat: np.ndarray):
    delta_pairs = []
    rho_pairs = []
    for i in range(len(theta)):
        for j in range(i + 1, len(theta)):
            delta_pairs.append(abs(theta[j] - theta[i]))
            rho_pairs.append(rho_mat[i, j])
    return np.array(delta_pairs), np.array(rho_pairs)


def run_fig3_manifold_simulation(cfg: Fig3Config):
    """
    Single fixed network forward pass on the quarter-circle manifold.
    Returns theta, xs_all (n_theta, D_max, N), and binned rho per layer (1-indexed).
    """
    np.random.seed(cfg.sim_seed)
    theta_rng = np.random.default_rng(cfg.manifold_seed)
    theta, us = make_quarter_circle_inputs(cfg.M, cfg.n_theta, theta_rng)
    make_nlsh, _ = _import_code_rich()
    nlsh = make_nlsh(cfg.M, cfg.N, cfg.g, cfg.Q, cfg.D_max)

    xs_all = []
    for u in us:
        xs, _ = nlsh(u)
        xs_all.append(xs)
    xs_all = np.array(xs_all)

    delta_pairs, _ = _pairwise_delta_rho(theta, _population_preactivation_corr_matrix(xs_all[:, 0, :]))
    dmax = float(np.max(delta_pairs))

    rho_by_layer = {}
    for L in range(1, cfg.D_max + 1):
        rho_mat = _population_preactivation_corr_matrix(xs_all[:, L - 1, :])
        dp, rp = _pairwise_delta_rho(theta, rho_mat)
        rho_by_layer[L] = _binned_mean_corr_vs_delta(dp, rp, n_bins=cfg.n_corr_bins, dmax=dmax)

    var_by_layer = preactivation_variances_by_layer(xs_all)
    return theta, xs_all, rho_by_layer, var_by_layer


def empirical_mean_field_width_vs_depth(cfg: Fig3Config) -> tuple[np.ndarray, np.ndarray]:
    """Mean place-field width (radians) vs network depth D."""
    make_nlsh, get_widths_gaps = _import_code_rich()
    theta_rng = np.random.default_rng(cfg.manifold_seed)
    theta, us = make_quarter_circle_inputs(cfg.M, cfg.n_theta, theta_rng)
    depths = list(cfg.depth_sweep)
    mean_widths = []

    for D in depths:
        nlsh = make_nlsh(cfg.M, cfg.N, cfg.g, cfg.Q, D)
        xs_all = []
        for u in us:
            xs, _ = nlsh(u)
            xs_all.append(xs)
        xs_all = np.array(xs_all)
        preact = xs_all[:, D - 1, :] / cfg.g - cfg.thresh_softplus
        rates = soft_plus(preact, cfg.beta_softplus)
        widths = []
        for r in rates.T:
            w, _ = get_widths_gaps(r, theta, cfg.r_th_field)
            widths.extend(w.tolist())
        mean_widths.append(float(np.mean(widths)) if widths else np.nan)

    return np.array(depths, dtype=float), np.array(mean_widths)


def save_fig3_figure(dpi: int = 200):
    """Write fig_3 to overleaf/ and paper/figures/."""
    overleaf_dir = _get_overleaf_dir()
    fig_dir = _get_figures_dir()
    os.makedirs(overleaf_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)
    for directory in (overleaf_dir, fig_dir):
        plt.savefig(os.path.join(directory, "fig_3.png"), dpi=dpi, bbox_inches="tight")
        plt.savefig(os.path.join(directory, "fig_3.pdf"), dpi=dpi, bbox_inches="tight")
    plt.close()


def compute_regime_A_validation(
    depth: int = 8,
    rho0: float = 0.30,
    sigma_w: float = 1.20,
    sigma_b: float = 0.10,
    K_large: int = 1024,
    width: int = 6000,
    n_trials: int = 5,
    d_input: int = 4096,
    seed: int = 0,
):
    """Regime A: large fan-in NNGP validation (two fixed inputs, scalar rho per layer)."""
    rng = np.random.default_rng(seed)
    x, y = make_correlated_inputs(d_input, rho0, rng, normalize_to_sqrt_d=True)
    widths = [width] * depth
    corr_trials = []
    for _ in range(n_trials):
        out = simulate_K_in_two_inputs(
            x, y, widths, K_large, sigma_w, sigma_b, rng=rng, replace_parents=True,
        )
        corr_trials.append(out["corr"])
    corr_emp = np.mean(corr_trials, axis=0)
    corr_std = np.std(corr_trials, axis=0)
    theory = theory_large_fanin_tanh(x, y, depth, sigma_w, sigma_b, n_gh=40)
    layers = np.arange(1, depth + 1)
    return layers, corr_emp, corr_std, theory["corr"]


def plot_signal_tradeoff_on_ax(
    ax,
    g_mark: float = 5.0,
    sigma_b: float = 0.10,
    depth: int = 8,
    rho0: float = 0.9,
    n_points: int = 40,
    colors: Optional[dict] = None,
):
    """Signal vs correlation-decay trade-off (theory), with paper gain marked."""
    c = colors or FIG3_COLORS
    sigma_max = max(2.5, g_mark + 0.3)
    sigma_w_range = np.linspace(0.5, sigma_max, n_points)
    final_corrs = []
    final_signals = []
    for sigma_w in sigma_w_range:
        profile = correlation_propagation_profile(
            rho0, sigma_w, sigma_b, depth, activation="tanh",
        )
        final_corrs.append(profile["corr"][-1])
        final_signals.append(profile["signal"][-1])
    final_corrs = np.array(final_corrs)
    final_signals = np.array(final_signals)

    ax2 = ax.twinx()
    ax.plot(
        sigma_w_range, final_corrs, "-", color=c["rho"], lw=2.2,
        label=r"$\rho_L$ (theory)",
    )
    ax2.plot(
        sigma_w_range, final_signals, "--", color=c["signal"], lw=2.2,
        label=r"$\sqrt{\Sigma_{xx}}$ (theory)",
    )
    if sigma_w_range.min() <= g_mark <= sigma_w_range.max():
        ax.axvline(g_mark, color=c["accent"], ls=":", lw=1.6, alpha=0.9)
        ax.text(
            g_mark, 0.97, rf"$g={g_mark}$",
            transform=ax.get_xaxis_transform(), fontsize=8, va="top", ha="center",
            color=c["accent"],
        )
    ax.set_xlabel(r"Gain $\sigma_w$")
    ax.set_ylabel(r"Final $\rho_L$", color=c["rho"])
    ax2.set_ylabel(r"Final signal $\sqrt{\Sigma_{xx}}$", color=c["signal"])
    ax.tick_params(axis="y", labelcolor=c["rho"])
    ax2.tick_params(axis="y", labelcolor=c["signal"])
    ax.set_xlim(sigma_w_range.min(), sigma_w_range.max())
    lines1, lab1 = ax.get_legend_handles_labels()
    lines2, lab2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, lab1 + lab2, loc="center right", fontsize=8, frameon=False)
    _fig3_panel_style(ax, twin_ax=ax2)


def plot_fig3_minimal(cfg: Fig3Config = Fig3Config()):
    """
    Deprecated: use code/main_theory.py (Regime A network; theory/sim matched).
    Legacy nlsh-based Fig. 3 retained for --mode fig3 only.
    """
    print("  [Fig 3] Generating expanded theory + simulation figure...")
    set_plot_style()
    g = cfg.g
    sigma_b = cfg.sigma_b

    print("    Running single-network manifold simulation...")
    _, _, rho_by_layer, _ = run_fig3_manifold_simulation(cfg)
    d1, r1 = rho_by_layer[1]

    fig = plt.figure(figsize=(12, 9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.95], hspace=0.38, wspace=0.32)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    c = FIG3_COLORS
    depth_colors = c["depth"]
    if len(cfg.layers_plot) > len(depth_colors):
        depth_colors = sns.color_palette("colorblind", len(cfg.layers_plot))

    # ---- (a) Manifold: simulation only (place-field network) ----
    for i, L in enumerate(cfg.layers_plot):
        d_sim, rho_sim = rho_by_layer[L]
        ax_a.plot(
            d_sim, rho_sim, color=depth_colors[i], lw=2.2, label=f"$L={L}$",
        )
    ax_a.set_xlim(0, np.pi / 2)
    ax_a.set_ylim(-0.05, 1.05)
    ax_a.set_xlabel(r"Angular separation $\Delta\theta$")
    ax_a.set_ylabel(r"Preactivation correlation $\rho_L$")
    ax_a.set_title(r"(a) Manifold: $\rho_L(\Delta\theta)$ (sim, $g=5$)")
    ax_a.legend(loc="upper right", fontsize=8, frameon=False)
    _fig3_panel_style(ax_a)

    # ---- (b) Correlation length vs field width (simulation) ----
    depths = np.array(cfg.depth_sweep, dtype=float)
    ell_sim = sim_correlation_length_vs_depth(rho_by_layer, cfg.depth_sweep)
    _, mean_widths = empirical_mean_field_width_vs_depth(cfg)

    def _rescale01(y):
        y = np.asarray(y, dtype=float)
        lo, hi = np.nanmin(y), np.nanmax(y)
        if hi - lo < 1e-12:
            return np.zeros_like(y)
        return (y - lo) / (hi - lo)

    ax_b.plot(
        depths, _rescale01(ell_sim), "o-", color=c["ell"], lw=2.2, ms=5,
        markerfacecolor="white", markeredgewidth=1.2, markeredgecolor=c["ell"],
        label=r"$\ell_L$",
    )
    ax_b.plot(
        depths, _rescale01(mean_widths), "s-", color=c["width"], lw=2.2, ms=5,
        markerfacecolor="white", markeredgewidth=1.2, markeredgecolor=c["width"],
        label="field width",
    )
    ax_b.set_xlabel("Depth $L$")
    ax_b.set_ylabel("Rescaled value")
    ax_b.set_title(r"(b) $\ell_L$ and field width vs depth (sim)")
    ax_b.legend(loc="upper right", fontsize=8, frameon=False)
    _fig3_panel_style(ax_b)

    # ---- (c) Regime A: NNGP validation (scalar rho, large K) ----
    print("    Running Regime A validation...")
    layers_A, corr_emp_A, corr_std_A, corr_th_A = compute_regime_A_validation()
    ax_c.errorbar(
        layers_A, corr_emp_A, yerr=corr_std_A, fmt="o", capsize=3, ms=5,
        color=c["sim"], ecolor=c["sim"], mfc="white", mec=c["sim"], mew=1.2,
        label="simulation",
    )
    ax_c.plot(layers_A, corr_th_A, "-", color=c["theory"], lw=2.2, label="Gaussian recursion")
    ax_c.set_xlabel("Layer $L$")
    ax_c.set_ylabel(r"Preactivation correlation $\rho_L$")
    ax_c.set_title(r"(c) NNGP check ($\sigma_w=1.2$, $\rho_0=0.3$, large $K$)")
    ax_c.legend(loc="best", fontsize=8, frameon=False)
    _fig3_panel_style(ax_c)

    # ---- (d) Signal vs decay trade-off; mark paper gain ----
    print("    Computing signal--decay trade-off...")
    plot_signal_tradeoff_on_ax(
        ax_d, g_mark=g, sigma_b=0.10, depth=8, rho0=0.9, colors=c,
    )
    ax_d.set_title(r"(d) Gain trade-off (theory; $L=8$, $\rho_0=0.9$)")

    save_fig3_figure(dpi=200)
    print("    [OK] Saved: overleaf/fig_3.pdf, paper/figures/fig_3.pdf")


# ============================================================
# Demo: verify both regimes + extra checks
# ============================================================
def run_demo(mode: str = "story", cfg: StoryConfig = StoryConfig()):
    """
    mode:
      - story: only the core figures supporting the NLSH/place-field narrative
      - all: story + additional exploratory/diagnostic plots
    """
    # Always save figures in paper/figures for LaTeX
    os.makedirs(_get_figures_dir(), exist_ok=True)
    
    print("=" * 70)
    print(f"Generating plots (mode={mode})")
    print("=" * 70)
    _print_cfg(cfg)
    
    rng = np.random.default_rng(0)

    # Problem size / parameters
    d = 4096
    rho0 = 0.30
    depth = 8

    sigma_w = 1.20
    sigma_b = 0.10

    x, y = make_correlated_inputs(d, rho0, rng, normalize_to_sqrt_d=True)
    layers = np.arange(1, depth + 1)

    # --------------------------------------------
    # Regime A: large fan-in -> Gaussian recursion
    # --------------------------------------------
    if mode == "all":
        print("\n[Diagnostics] Regime A: large fan-in -> Gaussian recursion")
        # Choose K large (sparse but many parents), and width large so self-averaging works.
        K_large = 1024
        widths_A = [6000] * depth
        n_trials_A = 5

        print(f"  Running {n_trials_A} simulation trials...")
        corr_trials = []
        for trial in range(n_trials_A):
            print(f"    Trial {trial+1}/{n_trials_A}...")
            out = simulate_K_in_two_inputs(
                x, y, widths_A, K_large, sigma_w, sigma_b,
                rng=rng, replace_parents=True
            )
            corr_trials.append(out["corr"])

        corr_emp_A = np.mean(corr_trials, axis=0)
        corr_std_A = np.std(corr_trials, axis=0)

        theory_A = theory_large_fanin_tanh(x, y, depth, sigma_w, sigma_b, n_gh=40)

        plt.figure()
        plt.errorbar(layers, corr_emp_A, yerr=corr_std_A, fmt="o", capsize=3, label="simulation (K large)")
        plt.plot(layers, theory_A["corr"], label="Gaussian recursion (theory)")
        plt.xlabel("layer")
        plt.ylabel("preactivation corr")
        plt.title("Regime A: sparse but large fan-in")
        plt.legend()
        plt.tight_layout()
        save_figure("regime_A_large_fanin", dpi=150)
        print("  [OK] Saved: regime_A_large_fanin.png/pdf")
    
    # --------------------------------------------
    # Regime B: fixed K -> distributional recursion
    # --------------------------------------------
    if mode == "all":
        print("\n[Diagnostics] Regime B: fixed K -> distributional recursion")
        K_fixed = 20
        widths_B = [12000] * depth
        n_trials_B = 3

        print(f"  Running {n_trials_B} simulation trials...")
        corr_trials_B = []
        gamma_emp_trials = []
        gamma_pred_trials = []
        mom_err_trials = []

        for trial in range(n_trials_B):
            print(f"    Trial {trial+1}/{n_trials_B}...")
            simB = simulate_K_in_two_inputs(
                x, y, widths_B, K_fixed, sigma_w, sigma_b,
                rng=rng, replace_parents=True
            )
            corr_trials_B.append(simB["corr"])
            gamma_emp_trials.append(simB["gamma_var_emp"])
            gamma_pred_trials.append(simB["gamma_var_pred"])

            pred_next = sigma_w**2 * simB["mom_act_xy"][:-1] + sigma_b**2
            actual_next = simB["Sigma_xy"][1:]
            mom_err_trials.append(np.max(np.abs(pred_next - actual_next)))

        corr_emp_B = np.mean(corr_trials_B, axis=0)
        corr_std_B = np.std(corr_trials_B, axis=0)

        gamma_emp_B = np.mean(gamma_emp_trials, axis=0)
        gamma_pred_B = np.mean(gamma_pred_trials, axis=0)
        mom_err = float(np.mean(mom_err_trials))

        print("  Computing population dynamics prediction (this may take a moment)...")
        popB = population_dynamics_fixedK(x, y, depth, K_fixed, sigma_w, sigma_b, S=200000, rng=rng)
        print("  Population dynamics completed.")

        theory_wrong = theory_large_fanin_tanh(x, y, depth, sigma_w, sigma_b, n_gh=40)

        plt.figure()
        plt.errorbar(layers, corr_emp_B, yerr=corr_std_B, fmt="o", capsize=3, label="simulation (fixed K)")
        plt.plot(layers, popB["corr"], label="population dynamics (fixed K theory)")
        plt.plot(layers, theory_wrong["corr"], linestyle=":", label="Gaussian recursion (not valid for fixed K)")
        plt.xlabel("layer")
        plt.ylabel("preactivation corr")
        plt.title("Regime B: very sparse fixed fan-in")
        plt.legend()
        plt.tight_layout()
        save_figure("regime_B_fixed_fanin", dpi=150)
        print("  [OK] Saved: regime_B_fixed_fanin.png/pdf")

        print("  Generating 1/K fluctuation plot...")
        plt.figure()
        plt.plot(layers, gamma_emp_B, marker="o", label="Var_i(gamma_xy) empirical")
        plt.plot(layers, gamma_pred_B, marker="o", label="Var_i(gamma_xy) predicted ~ 1/K")
        plt.xlabel("layer")
        plt.ylabel("variance across neurons")
        plt.title("Fixed-K check: 1/K conditional-covariance fluctuations")
        plt.legend()
        plt.tight_layout()
        save_figure("fixed_K_fluctuations", dpi=150)
        print("  [OK] Saved: fixed_K_fluctuations.png/pdf")

        print("Fixed-K moment recursion check: mean(max abs error) over trials =", mom_err)
    
    print("\n" + "=" * 70)
    print("Story figures: correlation deformation -> separation -> sweet spot")
    print("=" * 70)

    # Key figure: rho0 -> rho_L deformation across depth
    plot_correlation_decay_similar_inputs(cfg)

    # Key figure: deformation phase diagrams over rho0 and sigma_w
    plot_correlation_deformation_phase_diagrams(cfg)

    # Key figure: near-vs-far separation + signal propagation contours
    plot_placecell_separation_and_sweetspot(cfg)
    
    if mode == "all":
        print("\n" + "=" * 70)
        print("Additional plots (optional diagnostics)")
        print("=" * 70)

        plot_depth_dependent_decay()
        plot_decay_rate_vs_parameters()
        plot_decay_rate_heatmap()
        plot_erf_gamma_tuning()
        plot_signal_vs_decay_tradeoff()
        plot_decay_and_signal_multipanel()
        plot_correlation_map_decay_regions()
        plot_fixed_point_analysis()
        plot_decay_propagation_phase_diagram()
        plot_sweet_spot_visualization()
    
    print("\n" + "=" * 70)
    print("All plots generated successfully!")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["story", "all", "fig3"],
        default="story",
        help="Which figures to generate",
    )
    args = parser.parse_args()
    if args.mode == "fig3":
        plot_fig3_minimal(Fig3Config())
    else:
        run_demo(mode=args.mode, cfg=StoryConfig())


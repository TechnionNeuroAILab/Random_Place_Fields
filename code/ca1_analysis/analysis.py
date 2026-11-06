"""Place-field and population-correlation statistics of rate maps.

A field is a run of contiguous bins where the rate exceeds ``r_th`` times the
map's maximum, as in Figs. 2 and 3. Bins that are NaN (not visited) are ignored.
"""

from __future__ import annotations

import numpy as np

try:
    from .load_data import RateMaps
except ImportError:
    from load_data import RateMaps


def field_runs(above: np.ndarray) -> np.ndarray:
    """(start, stop) bin indices of the runs of True values."""
    change = np.diff(np.concatenate([[0], np.asarray(above, dtype=int).ravel(), [0]]))
    start, stop = np.flatnonzero(change == 1), np.flatnonzero(change == -1)
    if start.size == 0:
        return np.zeros((0, 2), dtype=int)
    return np.column_stack([start, stop])


def map_fields(r: np.ndarray, x: np.ndarray, r_th: float = 0.2) -> dict:
    """Fields of one rate map: their number, widths and gaps (m), and the coverage."""
    y = np.asarray(r, dtype=float).ravel().copy()
    y[~np.isfinite(y)] = np.nan
    dx = float(np.median(np.diff(x))) if x.size > 1 else 0.2
    valid = np.isfinite(y)
    finite = y[valid]
    positive = finite[finite > 1e-6]
    out = dict(n_fields=0, widths=np.array([]), gaps=np.array([]), coverage=0.0,
               log_activity=np.log10(positive) if positive.size else np.array([]))
    peak = float(np.max(finite)) if finite.size else 0.0
    if not np.isfinite(peak) or peak <= 0:
        return out
    above = np.zeros_like(y, dtype=bool)
    above[valid] = finite > (r_th * peak)
    runs = field_runs(above)
    out.update(n_fields=len(runs), coverage=float(np.mean(above[valid])),
               widths=(runs[:, 1] - runs[:, 0]) * dx if len(runs) else np.array([]),
               gaps=(runs[1:, 0] - runs[:-1, 1]) * dx if len(runs) > 1 else np.array([]))
    return out


def collect_field_stats(maps: RateMaps, r_th: float = 0.2) -> dict[str, np.ndarray]:
    """Field statistics pooled over all maps (per map: coverage, n_fields; per field: widths, gaps)."""
    per_map = [map_fields(row, maps.x, r_th) for row in maps.rates]
    pooled = lambda key: np.asarray([v for f in per_map for v in f[key]], dtype=float)
    return {
        "coverage": np.asarray([f["coverage"] for f in per_map], dtype=float),
        "n_fields": np.asarray([f["n_fields"] for f in per_map], dtype=float),
        "widths": pooled("widths"),
        "gaps": pooled("gaps"),
        "log_activity": pooled("log_activity"),
    }


def population_correlation_profile(rates: np.ndarray, x: np.ndarray, n_bins: int = 48) -> tuple[np.ndarray, np.ndarray]:
    """Population-vector correlation rho(dx) as a function of the distance dx between positions.

    The maps are the columns of the population matrix; the cosine similarity of every pair of
    positions is averaged in ``n_bins`` bins of dx up to half the track. Positions visited by
    fewer than 15% of the maps are dropped, and missing bins of the others count as 0.
    """
    r = np.asarray(rates, dtype=float)
    x = np.asarray(x, dtype=float)
    occupied = np.isfinite(r).sum(axis=0) >= max(8, int(0.15 * r.shape[0]))
    if occupied.sum() < 8:
        occupied = np.isfinite(r).any(axis=0)
    x_use = x[occupied]
    z = np.nan_to_num(r[:, occupied].T, nan=0.0)          # positions x maps
    n_pos = z.shape[0]
    if n_pos < 4:
        return np.array([0.0]), np.array([1.0])
    sig = (z @ z.T) / max(z.shape[1], 1)
    diag = np.sqrt(np.maximum(np.diag(sig), 1e-12))
    rho_mat = sig / (diag[:, None] * diag[None, :] + 1e-12)
    ii, jj = np.triu_indices(n_pos, k=1)
    deltas = np.concatenate([[0.0], np.abs(x_use[ii] - x_use[jj])])
    rhos = np.concatenate([[1.0], rho_mat[ii, jj]])
    span = float(x_use[-1] - x_use[0]) if x_use.size > 1 else 1.0
    edges = np.linspace(0.0, max(0.5 * span, 1e-6), n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    means = np.full(n_bins, np.nan)
    for b in range(n_bins):
        mask = (deltas >= edges[b]) & (deltas < edges[b + 1])
        if np.any(mask):
            means[b] = float(np.mean(rhos[mask]))
    ok = np.isfinite(means)
    if not np.any(ok):
        return np.array([0.0]), np.array([1.0])
    return centers[ok], means[ok]


def half_correlation_width(delta: np.ndarray, rho: np.ndarray, frac: float = 0.5) -> float:
    """Distance at which rho(dx)/rho(0) first falls to ``frac`` (linear interpolation)."""
    y = np.asarray(rho, dtype=float)
    x = np.asarray(delta, dtype=float)
    if y.size == 0 or not np.isfinite(y[0]) or abs(y[0]) < 1e-12:
        return float("nan")
    y = y / y[0]
    below = np.flatnonzero(y <= frac)
    if below.size == 0:
        return float("nan")
    i = int(below[0])
    if i == 0:
        return float(x[0])
    y0, y1 = y[i - 1], y[i]
    x0, x1 = x[i - 1], x[i]
    if not np.isfinite(y0) or not np.isfinite(y1) or abs(y1 - y0) < 1e-12:
        return float(x[i])
    t = (frac - y0) / (y1 - y0)
    return float(x0 + t * (x1 - x0))

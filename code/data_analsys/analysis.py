"""Field detection and spatial-correlation statistics for linearized CA1 maps.

Field definition matches the model figures (Fig. 2e, Fig. 3): contiguous bins
where the firing rate exceeds ``r_th`` times that map's maximum. Optionally the
local-peak detector from Maimon et al. Nature 2026 can be used instead.

Spatial correlation matches Fig. 3: for lag Δx, average the cosine similarity
of (optionally mean-centered) rate maps at positions x and x+Δx.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

try:
    from .load_data import RateMaps
except ImportError:
    from load_data import RateMaps

LOG_ACTIVITY_FLOOR = 1e-6


def get_seg(mask: np.ndarray, min_gap: int = 1) -> np.ndarray:
    """Start/stop indices of True runs; merge runs separated by < min_gap bins."""
    included = np.asarray(mask, dtype=int).ravel()
    change = np.diff(np.concatenate([[0], included, [0]]))
    start = np.flatnonzero(change == 1)
    stop = np.flatnonzero(change == -1)
    if start.size == 0:
        return np.zeros((0, 2), dtype=int)
    keep_start = np.ones(len(start), dtype=bool)
    keep_stop = np.ones(len(stop), dtype=bool)
    for i in range(len(stop) - 1):
        if (start[i + 1] - stop[i]) < min_gap:
            keep_start[i + 1] = False
            keep_stop[i] = False
    start = start[keep_start]
    stop = stop[keep_stop]
    return np.column_stack([start, stop])


def _valid_rate(r: np.ndarray) -> np.ndarray:
    y = np.asarray(r, dtype=float).ravel()
    y = y.copy()
    y[~np.isfinite(y)] = np.nan
    return y


@dataclass
class MapFields:
    n_fields: int
    widths_m: np.ndarray
    gaps_m: np.ndarray
    coverage: float
    bounds: np.ndarray  # (n_fields, 2) bin indices
    peak_hz: float
    log_activity: np.ndarray


def detect_fields_model(
    r: np.ndarray,
    x: np.ndarray,
    r_th: float = 0.2,
    min_gap: int = 1,
    min_bins: int = 1,
) -> MapFields:
    """Contiguous bins with r > r_th * max(r). Matches Fig. 2 / Fig. 3."""
    y = _valid_rate(r)
    dx = float(np.median(np.diff(x))) if x.size > 1 else 0.2
    valid = np.isfinite(y)
    finite = y[valid]
    pos = finite[finite > LOG_ACTIVITY_FLOOR]
    log_activity = np.log10(pos) if pos.size else np.array([])
    peak = float(np.max(finite)) if finite.size else 0.0
    if not np.isfinite(peak) or peak <= 0:
        return MapFields(0, np.array([]), np.array([]), 0.0, np.zeros((0, 2), dtype=int), 0.0, log_activity)
    above = np.zeros_like(y, dtype=bool)
    above[valid] = finite > (r_th * peak)
    bounds = get_seg(above, min_gap=min_gap)
    if min_bins > 1 and len(bounds):
        keep = (bounds[:, 1] - bounds[:, 0]) >= int(min_bins)
        bounds = bounds[keep]
    widths = (bounds[:, 1] - bounds[:, 0]) * dx if len(bounds) else np.array([])
    gaps = (bounds[1:, 0] - bounds[:-1, 1]) * dx if len(bounds) > 1 else np.array([])
    coverage = float(np.mean(above[valid]))
    return MapFields(len(bounds), widths, gaps, coverage, bounds, peak, log_activity)


def detect_fields_experimental(r: np.ndarray, x: np.ndarray, min_peak_hz: float = 1.0) -> MapFields:
    """Local-peak detector from Maimon et al. 2026 Methods (rate maps only).

    Spike-based 5–95% field size, lap-stability, and local SI tests are skipped
    because the provided files are treated as rate maps.
    """
    y = _valid_rate(r)
    dx = float(np.median(np.diff(x))) if x.size > 1 else 0.2
    finite = y[np.isfinite(y)]
    pos = finite[finite > LOG_ACTIVITY_FLOOR]
    log_activity = np.log10(pos) if pos.size else np.array([])
    peak = float(np.nanmax(y)) if finite.size else 0.0
    n = y.size
    if n < 5 or not np.isfinite(peak) or peak <= 0:
        return MapFields(0, np.array([]), np.array([]), 0.0, np.zeros((0, 2), dtype=int), peak, log_activity)

    filled = np.where(np.isfinite(y), y, -np.inf)
    peaks = []
    for i in range(1, n - 1):
        if filled[i] > min_peak_hz and filled[i] >= filled[i - 1] and filled[i] > filled[i + 1]:
            peaks.append(i)
    if not peaks:
        return MapFields(0, np.array([]), np.array([]), 0.0, np.zeros((0, 2), dtype=int), peak, log_activity)

    peaks = sorted(peaks, key=lambda i: filled[i], reverse=True)
    kept: list[int] = []
    for p in peaks:
        discard = False
        for q in list(kept):
            lo, hi = (p, q) if p < q else (q, p)
            valley = float(np.nanmin(y[lo:hi + 1]))
            larger = max(filled[p], filled[q])
            if np.isfinite(valley) and valley > 0.5 * larger:
                if filled[p] < filled[q]:
                    discard = True
                    break
                kept.remove(q)
        if not discard:
            kept.append(p)
    kept = sorted(kept)

    bounds = []
    for p in kept:
        thr = 0.2 * filled[p]
        lo = p
        while lo > 0 and np.isfinite(y[lo - 1]) and y[lo - 1] >= thr:
            lo -= 1
        hi = p
        while hi < n - 1 and np.isfinite(y[hi + 1]) and y[hi + 1] >= thr:
            hi += 1
        bounds.append((lo, hi + 1))
    if not bounds:
        return MapFields(0, np.array([]), np.array([]), 0.0, np.zeros((0, 2), dtype=int), peak, log_activity)
    bounds_arr = np.array(bounds, dtype=int)
    order = np.argsort(bounds_arr[:, 0])
    bounds_arr = bounds_arr[order]
    widths = (bounds_arr[:, 1] - bounds_arr[:, 0]) * dx
    gaps = (bounds_arr[1:, 0] - bounds_arr[:-1, 1]) * dx
    gaps = gaps[gaps >= 0]
    covered = np.zeros(n, dtype=bool)
    for lo, hi in bounds_arr:
        covered[lo:hi] = True
    valid = np.isfinite(y)
    coverage = float(np.mean(covered[valid])) if valid.any() else 0.0
    return MapFields(len(bounds_arr), widths, gaps, coverage, bounds_arr, peak, log_activity)


@dataclass
class TunnelStats:
    length_m: float
    coverage: np.ndarray
    n_fields: np.ndarray
    widths: np.ndarray
    gaps: np.ndarray
    log_activity: np.ndarray
    peaks: np.ndarray
    delta_m: np.ndarray
    rho: np.ndarray
    half_width_m: float
    mean_width_m: float
    bin_m: float = 0.0
    example_idx: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))


def collect_field_stats(
    maps: RateMaps,
    r_th: float = 0.2,
    mode: str = "model",
    min_bins: int = 1,
) -> dict[str, np.ndarray]:
    detect = detect_fields_model if mode == "model" else detect_fields_experimental
    coverage, n_fields, peaks = [], [], []
    widths, gaps, log_activity = [], [], []
    for row in maps.rates:
        if mode == "model":
            fld = detect(row, maps.x, r_th, min_bins=min_bins)
        else:
            fld = detect(row, maps.x)
        coverage.append(fld.coverage)
        n_fields.append(fld.n_fields)
        peaks.append(fld.peak_hz)
        widths.extend(fld.widths_m.tolist())
        gaps.extend(fld.gaps_m.tolist())
        log_activity.extend(fld.log_activity.tolist())
    return {
        "coverage": np.asarray(coverage, dtype=float),
        "n_fields": np.asarray(n_fields, dtype=float),
        "widths": np.asarray(widths, dtype=float),
        "gaps": np.asarray(gaps, dtype=float),
        "log_activity": np.asarray(log_activity, dtype=float),
        "peaks": np.asarray(peaks, dtype=float),
    }


def population_correlation_profile(
    rates: np.ndarray,
    x: np.ndarray,
    n_bins: int = 48,
    max_lag_m: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Population-vector correlation vs spatial lag, matching Fig. 3 ρ_L(Δθ).

    For activity matrix Z (positions × neurons),
    ρ_ij = (z_i · z_j) / (||z_i|| ||z_j||), then average pairs with the same |x_i−x_j|.
    Occupied bins only; missing occupancy is treated as 0.
    """
    r = np.asarray(rates, dtype=float)
    x = np.asarray(x, dtype=float)
    n_cells = r.shape[0]
    occupied = np.isfinite(r).sum(axis=0) >= max(8, int(0.15 * n_cells))
    if occupied.sum() < 8:
        occupied = np.isfinite(r).any(axis=0)
    x_use = x[occupied]
    z = np.nan_to_num(r[:, occupied].T, nan=0.0)
    n_pos = z.shape[0]
    if n_pos < 4:
        return np.array([0.0]), np.array([1.0])
    sig = (z @ z.T) / max(z.shape[1], 1)
    diag = np.sqrt(np.maximum(np.diag(sig), 1e-12))
    rho_mat = sig / (diag[:, None] * diag[None, :] + 1e-12)
    ii, jj = np.triu_indices(n_pos, k=1)
    deltas = np.abs(x_use[ii] - x_use[jj])
    rhos = rho_mat[ii, jj]
    deltas = np.concatenate([[0.0], deltas])
    rhos = np.concatenate([[1.0], rhos])
    span = float(x_use[-1] - x_use[0]) if x_use.size > 1 else 1.0
    dmax = float(max_lag_m) if max_lag_m is not None else 0.5 * span
    dmax = max(dmax, 1e-6)
    edges = np.linspace(0.0, dmax, n_bins + 1)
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


def choose_example_indices(maps: RateMaps, field_stats: dict[str, np.ndarray], n: int = 6) -> np.ndarray:
    """Prefer multi-field maps with a decent peak, spread across cells."""
    n_fields = field_stats["n_fields"]
    peaks = field_stats["peaks"]
    score = n_fields * np.log10(np.clip(peaks, 1e-3, None))
    order = np.argsort(score)[::-1]
    picked = []
    used_cells = set()
    for i in order:
        if not np.isfinite(score[i]) or peaks[i] < 1.0 or n_fields[i] < 1:
            continue
        cell = maps.cell_id[i]
        if cell in used_cells and len(picked) < n:
            continue
        picked.append(int(i))
        used_cells.add(cell)
        if len(picked) >= n:
            break
    if len(picked) < n:
        for i in order:
            if int(i) not in picked:
                picked.append(int(i))
            if len(picked) >= n:
                break
    return np.asarray(picked[:n], dtype=int)


def analyze_tunnel(maps: RateMaps, r_th: float = 0.2, mode: str = "model", n_examples: int = 6) -> TunnelStats:
    stats = collect_field_stats(maps, r_th=r_th, mode=mode)
    delta, rho = population_correlation_profile(maps.rates, maps.x)
    examples = choose_example_indices(maps, stats, n=n_examples)
    widths = stats["widths"]
    mean_width = float(np.nanmean(widths)) if widths.size else float("nan")
    return TunnelStats(
        length_m=maps.length_m,
        coverage=stats["coverage"],
        n_fields=stats["n_fields"],
        widths=widths,
        gaps=stats["gaps"],
        log_activity=stats["log_activity"],
        peaks=stats["peaks"],
        delta_m=delta,
        rho=rho,
        half_width_m=half_correlation_width(delta, rho),
        mean_width_m=mean_width,
        bin_m=float(maps.bin_m),
        example_idx=examples,
    )

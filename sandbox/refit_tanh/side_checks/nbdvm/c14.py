def field_runs(above):
    # Start/stop bin indices of the runs of True values in `above`.
    change = np.diff(np.concatenate([[0], above.astype(int), [0]]))
    return np.column_stack([np.flatnonzero(change == 1), np.flatnonzero(change == -1)])


def map_fields(rate, x, min_bins=1):
    # Fields of one rate map: number, widths and gaps (m), coverage, peak rate, log10 rates.
    y = np.asarray(rate, dtype=float).copy()
    y[~np.isfinite(y)] = np.nan
    dx = float(np.median(np.diff(x)))
    valid = np.isfinite(y)
    finite = y[valid]
    positive = finite[finite > 1e-6]
    out = dict(n_fields=0, widths=np.array([]), gaps=np.array([]), coverage=0.0, peak=0.0,
               log_activity=np.log10(positive) if positive.size else np.array([]))
    peak = float(np.max(finite)) if finite.size else 0.0
    if not np.isfinite(peak) or peak <= 0:
        return out
    above = np.zeros(y.shape, dtype=bool)
    above[valid] = finite > FIELD_THRESHOLD * peak
    runs = field_runs(above)
    if min_bins > 1 and len(runs):
        runs = runs[(runs[:, 1] - runs[:, 0]) >= min_bins]
    out.update(n_fields=len(runs), peak=peak, coverage=float(np.mean(above[valid])),
               widths=(runs[:, 1] - runs[:, 0]) * dx if len(runs) else np.array([]),
               gaps=(runs[1:, 0] - runs[:-1, 1]) * dx if len(runs) > 1 else np.array([]))
    return out


def field_stats(maps, min_bins=1):
    # Pool the per-map statistics of a RateMaps object.
    per_map = [map_fields(r, maps.x, min_bins) for r in maps.rates]
    return {
        "coverage": np.array([f["coverage"] for f in per_map]),
        "n_fields": np.array([f["n_fields"] for f in per_map], dtype=float),
        "peaks": np.array([f["peak"] for f in per_map]),
        "width_sum": np.array([f["widths"].sum() for f in per_map]),
        "widths": np.concatenate([f["widths"] for f in per_map]),
        "gaps": np.concatenate([f["gaps"] for f in per_map]),
        "log_activity": np.concatenate([f["log_activity"] for f in per_map]),
    }


def population_correlation(rates, x, n_bins=48):
    r = np.asarray(rates, dtype=float)
    occupied = np.isfinite(r).sum(axis=0) >= max(8, int(0.15 * r.shape[0]))
    if occupied.sum() < 8:
        occupied = np.isfinite(r).any(axis=0)
    x_use = x[occupied]
    z = np.nan_to_num(r[:, occupied].T, nan=0.0)                 # positions x maps
    sig = z @ z.T / max(z.shape[1], 1)
    d = np.sqrt(np.maximum(np.diag(sig), 1e-12))
    rho = sig / (d[:, None] * d[None, :] + 1e-12)
    ii, jj = np.triu_indices(len(x_use), k=1)
    lags = np.concatenate([[0.0], np.abs(x_use[ii] - x_use[jj])])
    vals = np.concatenate([[1.0], rho[ii, jj]])
    edges = np.linspace(0.0, max(0.5 * float(x_use[-1] - x_use[0]), 1e-6), n_bins + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])
    b = np.searchsorted(edges, lags, side="right") - 1          # lag bin of every pair
    keep = b < n_bins
    counts = np.bincount(b[keep], minlength=n_bins)
    sums = np.bincount(b[keep], vals[keep], minlength=n_bins)
    ok = counts > 0
    return centres[ok], sums[ok] / counts[ok]


def half_correlation_width(lag, rho, frac=0.5):
    y = np.asarray(rho, float) / rho[0]
    below = np.flatnonzero(y <= frac)
    if below.size == 0:
        return np.nan
    i = int(below[0])
    if i == 0:
        return float(lag[0])
    t = (frac - y[i - 1]) / (y[i] - y[i - 1])
    return float(lag[i - 1] + t * (lag[i] - lag[i - 1]))


def summarize(maps, min_bins=1):
    st = field_stats(maps, min_bins)
    st["lag_m"], st["rho"] = population_correlation(maps.rates, maps.x)
    st["half_width_m"] = half_correlation_width(st["lag_m"], st["rho"])
    st["bin_m"] = float(maps.bin_m)
    return st

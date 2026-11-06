def occupied_xlim(maps):
    idx = np.flatnonzero(np.isfinite(maps.rates).any(axis=0))
    return float(maps.x[idx[0]]), float(maps.x[idx[-1]])


def max_norm(r):
    y = np.nan_to_num(np.asarray(r, float), nan=0.0, posinf=0.0, neginf=0.0)
    return y / y.max() if y.max() > 0 else y


def filled_maps(ax, maps, idx, color, xlim):
    gap = 1.3
    for k, i in enumerate(np.asarray(idx, dtype=int)[:N_EXAMPLES]):
        floor = gap * (N_EXAMPLES - 1 - k)
        y = max_norm(maps.rates[i]) + floor
        ax.fill_between(maps.x, floor, y, color=color, alpha=ps.FILL_ALPHA, lw=0, zorder=2)
        ax.plot(maps.x, y, color=color, lw=0.7, zorder=3)
    ax.set_ylim(-0.08, gap * (N_EXAMPLES - 1) + 1.08)
    ax.set_xlim(*xlim)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)


def smallest_step(v):
    v = np.sort(np.unique(np.round(np.asarray(v, float), 8)))
    v = v[np.isfinite(v) & (v > 0)]
    diffs = np.diff(v)
    diffs = diffs[diffs > 1e-9]
    return float(diffs.min()) if diffs.size else 0.05


def length_bins(values, bin_sizes, xmax, target_bins):
    # Bin edges at half-integer multiples of the coarsest spatial step, about target_bins bins.
    quanta = [b for b in bin_sizes if b is not None and np.isfinite(b) and b > 0]
    quanta += [smallest_step(v[v > 0]) for v in values if np.sum(np.isfinite(v) & (v > 0)) >= 2]
    dx = max(quanta) if quanta else 0.05
    xmax = max(float(xmax), dx)
    step = max(1, int(np.ceil((xmax / target_bins) / dx))) * dx
    n = max(int(np.ceil((xmax + 0.5 * step) / step)), 1)
    return (np.arange(n + 1) - 0.5) * step


def hist_bins(key, d, m):
    vals = [np.asarray(s[key], float) for s in [d] + m]
    vals = [v[np.isfinite(v)] for v in vals]
    pooled = np.concatenate(vals)
    if key == "coverage":
        hi = float(np.clip(np.ceil(np.percentile(pooled, 99.5) * 10) / 10, 0.2, 1.0))
        return np.linspace(0.0, hi, 21)
    if key == "n_fields":
        return np.arange(-0.5, max(int(np.ceil(np.percentile(pooled, 99.5))), 6) + 1.5, 1.0)
    if key == "log_activity":
        return np.linspace(-3.0, 3.0, 31)
    return length_bins(vals, [d["bin_m"], m[0]["bin_m"]], max(1.0, float(np.percentile(pooled, 97))),
                       18 if key == "widths" else 22)


HIST_SPECS = (("coverage", "Coverage"), ("n_fields", "# Fields"), ("widths", "Field width (m)"),
              ("gaps", "Gap width (m)"), ("log_activity", "In-field log rate (z)"))

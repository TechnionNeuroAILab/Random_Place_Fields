def boot_cells(maps, stat, seed=0):
    # 95% interval of stat(map indices) over resamples of the cells.
    rng = np.random.default_rng(seed)
    _, cell = np.unique(maps.cell_id, return_inverse=True)
    rows = [np.flatnonzero(cell == c) for c in range(cell.max() + 1)]
    vals = [stat(np.concatenate([rows[c] for c in rng.integers(len(rows), size=len(rows))])) for _ in range(N_BOOT)]
    return np.nanpercentile(vals, [2.5, 97.5])


def over_networks(values):
    # Mean over networks and its 95% t-interval.
    v = np.asarray(values, float)
    half = stats.t.ppf(0.975, v.size - 1) * v.std(ddof=1) / np.sqrt(v.size)
    return np.array([v.mean(), v.mean() - half, v.mean() + half])


# a statistic of a set of maps, from their field statistics st and their indices idx
SUMMARIES = {
    "n_fields": lambda st, idx: np.mean(st["n_fields"][idx]),
    "sd_n_fields": lambda st, idx: np.std(st["n_fields"][idx]),
    "width": lambda st, idx: np.sum(st["width_sum"][idx]) / max(np.sum(st["n_fields"][idx]), 1),
    "coverage": lambda st, idx: np.mean(st["coverage"][idx]),
}


def data_summary(maps, st):
    # {statistic: [value, low, high]} of the data, with bootstrap intervals over cells.
    out = {}
    for k, fn in SUMMARIES.items():
        out[k] = np.r_[fn(st, slice(None)), boot_cells(maps, lambda idx: fn(st, idx))]
    out["half_width"] = np.r_[st["half_width_m"], boot_cells(
        maps, lambda idx: half_correlation_width(*population_correlation(maps.rates[idx], maps.x)))]
    return out


def model_summary(net_stats):
    # {statistic: [mean, low, high]} over networks.
    out = {k: over_networks([fn(st, slice(None)) for st in net_stats]) for k, fn in SUMMARIES.items()}
    out["half_width"] = over_networks([st["half_width_m"] for st in net_stats if "half_width_m" in st])
    return out


data_ci = {ds: {L: data_summary(data[ds][L], data_stats[ds][L]) for L in data[ds]} for ds in data}
model_ci = {ds: {L: model_summary(model_nets[ds][L]) for L in data[ds]} for ds in data}

fmt = lambda v, p=2: f"{v[0]:.{p}f} [{v[1]:.{p}f}, {v[2]:.{p}f}]"
for ds in data:
    for L in sorted(data[ds]):
        d, m = data_ci[ds][L], model_ci[ds][L]
        print(f"{CHOSEN[ds]['label']} {L:3d} m, data | model:  # fields {fmt(d['n_fields'])} | {fmt(m['n_fields'])};  "
              f"field width {fmt(d['width'])} | {fmt(m['width'])} m;  half-width {fmt(d['half_width'])} | "
              f"{fmt(m['half_width'])} m;  coverage {fmt(d['coverage'], 3)} | {fmt(m['coverage'], 3)}")

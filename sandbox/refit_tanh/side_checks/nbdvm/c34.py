def load_scores(ds, scan):
    with open(os.path.join(SCORES_DIR, f"{ds}_scores_{scan}.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("gain", "eta", "scale", "loss"):
            r[k] = float(r[k])
        r["layer"] = int(float(r["layer"]))
    return [r for r in rows if np.isfinite(r["loss"])]


def loss_landscape(rows):
    # Minimum loss over eta and R, for every (depth, gain) of the scan.
    mat = np.full((len(SCAN.layers), len(SCAN.gains)), np.nan)
    for r in rows:
        i, j = SCAN.layers.index(r["layer"]), SCAN.gains.index(r["gain"])
        mat[i, j] = np.fmin(mat[i, j], r["loss"])
    return mat


def pct(arrays, q, default):
    v = np.concatenate([np.asarray(a, float)[np.isfinite(a)] for a in arrays])
    return max(float(default), float(np.percentile(v, q))) if v.size else float(default)


NONLIN_LABELS = {"tanh": "tanh", "erf": "erf", "relu": "ReLU", "softplus": "softplus"}


def plot_supplementary(ds):
    cfg = CHOSEN[ds]
    rows = load_scores(ds, SCAN.name)
    old_rows = load_scores(ds, nonlinearity_config().name)
    lengths = sorted(data[ds])
    dcol = dict(zip(lengths, ps.data_shades(len(lengths))))     # light -> dark = short -> long
    mcol = dict(zip(lengths, ps.model_shades(len(lengths))))
    d_st, m_st = data_stats[ds], model_stats[ds]
    track = "tunnel" if ds == "ca1_bats" else "track"

    W, H = ps.FIG_WIDTH_IN, 6.45
    fig = plt.figure(figsize=(W, H))
    add = lambda x, top, w, h: fig.add_axes((x / W, 1 - (top + h) / H, w / W, h / H))
    letter = lambda x, top, ch: ps.letter_at(fig, (x - 0.45) / W, 1 - (top - 0.07) / H, ch)

    for k, L in enumerate((lengths[0], lengths[-1])):            # a, b
        ax = add(0.55 + k * 3.35, 0.25, 3.0, 0.82)
        filled_maps(ax, data[ds][L], d_st[L]["example_idx"], dcol[L], occupied_xlim(data[ds][L]))
        ax.set_xlabel("Position (m)")
        ax.set_title(f"Data, {L} m {track}")
        letter(0.55 + k * 3.35, 0.25, "ab"[k])

    top = 1.78                                                   # c: loss landscape
    ax = add(0.55, top, 1.3, 1.05)
    mat = loss_landscape(rows)
    image = ax.imshow(mat, origin="lower", aspect="auto", cmap="Greys", vmax=np.nanpercentile(mat, 70))
    ax.plot(SCAN.gains.index(cfg["gain"]), SCAN.layers.index(cfg["layer"]), "o", ms=6, mfc="none",
            mec=ps.MODEL_COLOR, mew=1.4)
    ax.set_xticks(range(len(SCAN.gains)), [f"{g:g}" for g in SCAN.gains])
    ax.set_yticks(range(len(SCAN.layers)), [str(d) if d in (1, 4, 8, 12, 16) else "" for d in SCAN.layers])
    ax.tick_params(length=2)
    ax.set_xlabel("Gain g"); ax.set_ylabel("Depth D")
    ax.set_title("Fit loss, tanh")
    for s in ax.spines.values():
        s.set_visible(False)
    cax = add(1.92, top + 0.1, 0.07, 0.85)
    fig.colorbar(image, cax=cax); cax.tick_params(length=2)
    letter(0.55, top, "c")

    ax = add(2.95, top, 1.55, 1.05)                              # d: best loss per nonlinearity
    names = ("tanh", "erf", "relu", "softplus")
    best = [min([r["loss"] for r in old_rows if r["activation"] == n] or [np.nan]) for n in names]
    ax.bar(range(4), best, width=0.65, color=[ps.MODEL_COLOR if n == "tanh" else "0.75" for n in names])
    ax.set_xticks(range(4), [NONLIN_LABELS[n] for n in names])
    ax.set_ylabel("Min. fit loss"); ax.set_title("Best fit by nonlinearity")
    letter(2.95, top, "d")

    ax = add(5.35, top, 1.6, 1.05)                               # e: population correlation
    for L in lengths:
        ax.plot(d_st[L]["lag_m"], d_st[L]["rho"] / d_st[L]["rho"][0], color=dcol[L], lw=1.1)
        ax.plot(m_st[L]["lag_m"], m_st[L]["rho"] / m_st[L]["rho"][0], color=mcol[L], lw=1.1, ls=(0, (3, 1.5)))
    ax.axhline(0.5, color="0.6", lw=0.6, ls=(0, (1.5, 1.5)))
    ax.set_xlim(0, 4.0 * max(d_st[L]["half_width_m"] for L in lengths)); ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel(r"Spatial lag $\Delta x$ (m)"); ax.set_ylabel(r"$\rho(\Delta x)/\rho(0)$")
    ax.set_title("Population correlation")
    ax.legend(handles=[Line2D([], [], color=dcol[L], lw=1.1, label=f"{L} m") for L in lengths]
              + [Line2D([], [], color="0.3", lw=1.1, label="Data"),
                 Line2D([], [], color="0.3", lw=1.1, ls=(0, (3, 1.5)), label="Model")],
              loc="upper right", handlelength=1.4, labelspacing=0.25)
    letter(5.35, top, "e")

    top = 3.47                                                   # f-h: scaling with length
    specs = (("half_width", "Half-corr. width (m)", "Correlation half-width"),
             ("n_fields", "Mean # fields", "Fields per unit"),
             ("width", "Mean field width (m)", "Field width"))
    for k, (stat, ylabel, title) in enumerate(specs):
        x0 = (0.55, 2.95, 5.35)[k]
        ax = add(x0, top, 1.6, 0.95)
        for ci, kw in ((data_ci, dict(marker="o", color=ps.DATA_COLOR, label="Data")),
                       (model_ci, dict(marker="s", ls=(0, (3, 1.5)), color=ps.MODEL_COLOR, mfc="white", label="Model"))):
            v = np.array([ci[ds][L][stat] for L in lengths])          # value, low, high
            ax.errorbar(lengths, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], ms=3.2, lw=1.1,
                        elinewidth=0.8, capsize=1.5, **kw)
        ax.set_xticks(lengths, [str(L) for L in lengths])
        ax.set_xlabel(f"{track.capitalize()} length (m)"); ax.set_ylabel(ylabel); ax.set_title(title)
        ax.margins(y=0.15)
        if k == 0:
            ax.legend(loc="upper left", handlelength=2.0)
        letter(x0, top, "fgh"[k])

    top = 5.15                                                   # i-m: data histograms per length
    logs = np.concatenate([d_st[L]["log_activity"] for L in lengths])
    logs = logs[np.isfinite(logs)]
    hspecs = (("coverage", np.linspace(0, min(1.0, np.ceil(pct([d_st[L]["coverage"] for L in lengths], 99.5, 0.2) * 10) / 10), 21), "Coverage"),
              ("n_fields", np.arange(-0.5, max(8, int(np.ceil(pct([d_st[L]["n_fields"] for L in lengths], 99.5, 1.0)))) + 1.5), "# Fields"),
              ("widths", np.linspace(0, pct([d_st[L]["widths"] for L in lengths], 97, 1.0), 25), "Field width (m)"),
              ("gaps", np.linspace(0, pct([d_st[L]["gaps"] for L in lengths], 97, 1.0), 25), "Gap width (m)"),
              ("log_activity", np.linspace(max(-4.0, np.percentile(logs, 2)), np.percentile(logs, 98), 31), r"Log$_{10}$ firing rate"))
    for k, (key, bins, xlabel) in enumerate(hspecs):
        x0 = 0.55 + k * 1.345
        ax = add(x0, top, 0.98, 0.85)
        for L in lengths:
            v = np.asarray(d_st[L][key], float)
            v = v[np.isfinite(v)]
            if v.size:
                ax.hist(v, bins=bins, density=True, histtype="step", color=dcol[L], lw=1.0, label=f"{L} m")
        ax.set_xlim(bins[0] if key in ("n_fields", "log_activity") else 0.0, bins[-1])
        ax.xaxis.set_major_locator(plt.MaxNLocator(4 if key == "n_fields" else 3, integer=key == "n_fields"))
        ax.yaxis.set_major_locator(plt.MaxNLocator(3))
        ax.set_xlabel(xlabel)
        if k == 0:
            ax.set_ylabel("Prob. density")
            ax.legend(loc="upper right", handlelength=1.2, labelspacing=0.2, bbox_to_anchor=(1.06, 1.06))
        letter(x0 + 0.08, top, "ijklm"[k])

    ps.save(fig, os.path.join(OUT_DIR, cfg["fig"]))
    plt.show()


plot_supplementary("rich2014")    # Figure S2

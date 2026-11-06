W, H = ps.FIG_WIDTH_IN, 5.3
fig = plt.figure(figsize=(W, H))
add = lambda x, top, w, h: fig.add_axes((x / W, 1 - (top + h) / H, w / W, h / H))
row_label = lambda text, top, h: fig.text(0.02 / W, 1 - (top + 0.5 * h) / H, text, rotation=90,
                                          ha="left", va="center", fontsize=8)

for r, row in enumerate(fig3_rows):                       # a, b: example maps
    top = 0.24 + r * 1.33
    xlim = occupied_xlim(row["data_maps"])
    ax_d, ax_m = add(0.62, top, 2.95, 0.9), add(3.98, top, 2.95, 0.9)
    filled_maps(ax_d, row["data_maps"], row["data_idx"], ps.DATA_COLOR, xlim)
    filled_maps(ax_m, row["model_maps"], row["model_idx"], ps.MODEL_COLOR, xlim)
    for ax in (ax_d, ax_m):
        ax.set_xlabel("Position (m)")
    if r == 0:
        ax_d.set_title("Data"); ax_m.set_title("Model")
    row_label(CHOSEN[row["dataset"]]["label"], top, 0.9)
    ps.letter_at(fig, 0.0, 1 - (top - 0.06) / H, "ab"[r])

xs = [0.62 + i * 1.345 for i in range(5)]                  # c-g: histograms
for r, row in enumerate(fig3_rows):
    top = 3.12 + r * 1.0
    for c, (key, xlabel) in enumerate(HIST_SPECS):
        ax = add(xs[c], top, 0.98, 0.72)
        bins = hist_bins(key, row["data"], row["model"])
        v = np.asarray(row["data"][key], float)
        ax.hist(v[np.isfinite(v)], bins=bins, density=True, color=ps.DATA_COLOR, alpha=0.45, label="Data")
        # model: mean density over networks (line) and its 95% interval (band)
        dens = np.array([np.histogram(np.asarray(st[key], float), bins=bins, density=True)[0] for st in row["model"]])
        mean, lo, hi = np.apply_along_axis(over_networks, 0, dens)
        ax.stairs(hi, bins, baseline=lo, fill=True, color=ps.MODEL_COLOR, alpha=0.35, lw=0)
        ax.stairs(mean, bins, color=ps.MODEL_COLOR, lw=1.1, label="Model")
        ax.set_xlim(0.0 if key in ("widths", "gaps") else bins[0], bins[-1])
        ax.margins(y=0.05)
        ax.xaxis.set_major_locator(plt.MaxNLocator(4, integer=True) if key == "n_fields" else plt.MaxNLocator(3))
        ax.yaxis.set_major_locator(plt.MaxNLocator(3))
        if r == len(fig3_rows) - 1:
            ax.set_xlabel(xlabel)
        if c == 0:
            ax.set_ylabel("Prob. density")
        if r == 0:
            ps.letter_at(fig, (xs[c] - 0.4) / W, 1 - (top - 0.06) / H, "cdefg"[c])
            if key == "widths":
                ax.legend(loc="upper right", bbox_to_anchor=(1.04, 1.06), handlelength=1.2)
    row_label(CHOSEN[row["dataset"]]["label"], top, 0.72)

ps.save(fig, os.path.join(OUT_DIR, "fig_3"))
plt.show()

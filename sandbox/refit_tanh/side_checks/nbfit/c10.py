AXES = (("layer", "Depth D"), ("gain", "Gain g"), ("eta", r"Threshold $\eta$"), ("scale", "Input length R (m)"))

fig, axes = plt.subplots(2, 4, figsize=(ps.FIG_WIDTH_IN, 3.0))
for row, (ds, label) in zip(axes, DATASETS.items()):
    for ax, (p, xlabel) in zip(row, AXES):
        values = sorted({r[p] for r in scores[ds]})
        profile = [min(r["loss"] for r in scores[ds] if r[p] == v) for v in values]
        ax.plot(values, profile, "-o", color="0.3", ms=3, lw=1.0)
        ax.plot(CHOSEN[ds][p], min(r["loss"] for r in scores[ds] if r[p] == CHOSEN[ds][p]), "o", ms=7,
                mfc="none", mec=ps.MODEL_COLOR, mew=1.4)
        if p in ("gain", "scale"):
            ax.set_xscale("log")
            ax.set_xticks(values, [f"{v:g}" for v in values], fontsize=5.5, rotation=90)
            ax.minorticks_off()
        ax.set_xlabel(xlabel)
    row[0].set_ylabel(f"{label}\nmin. scan loss")
fig.tight_layout()
plt.show()

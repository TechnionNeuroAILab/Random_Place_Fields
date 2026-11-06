GAINS, LAYERS = cfg.gains, cfg.layers


def landscape(rows):
    # Minimum loss over eta and R for every (depth, gain).
    mat = np.full((len(LAYERS), len(GAINS)), np.nan)
    for r in rows:
        i, j = LAYERS.index(r["layer"]), GAINS.index(r["gain"])
        mat[i, j] = np.fmin(mat[i, j], r["loss"])
    return mat


fig, axes = plt.subplots(1, 2, figsize=(ps.FIG_WIDTH_IN * 0.6, 2.0))
for ax, (ds, label) in zip(axes, DATASETS.items()):
    mat = landscape(scores[ds])
    im = ax.imshow(mat, origin="lower", aspect="auto", cmap=ps.LOSS_CMAP, vmax=np.nanpercentile(mat, 70))
    ax.plot(GAINS.index(CHOSEN[ds]["gain"]), LAYERS.index(CHOSEN[ds]["layer"]), "o", ms=6, mfc="none",
            mec=ps.MODEL_COLOR, mew=1.4)
    ax.set_xticks(range(len(GAINS)), [f"{g:g}" for g in GAINS])
    ax.set_yticks(range(len(LAYERS)), [str(d) for d in LAYERS])
    ax.set_xlabel("Gain g"); ax.set_ylabel("Depth D")
    ax.set_title(f"{label} (min {np.nanmin(mat):.2f})")
    fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    for s in ax.spines.values():
        s.set_visible(False)
fig.tight_layout()
plt.show()

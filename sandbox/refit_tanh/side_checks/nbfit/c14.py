NONLIN = {"tanh": "tanh", "erf": "erf", "relu": "ReLU", "softplus": "softplus"}
old_cfg = match_params.nonlinearity_config()
old_scores = {ds: read_scores(ds, old_cfg.name) for ds in DATASETS}


def old_landscape(rows, act):
    mat = np.full((len(old_cfg.layers), len(old_cfg.gains)), np.nan)
    for r in rows:
        if r["activation"] == act:
            i, j = old_cfg.layers.index(r["layer"]), old_cfg.gains.index(r["gain"])
            mat[i, j] = np.fmin(mat[i, j], r["loss"])
    return mat


for ds, label in DATASETS.items():
    best_of = {act: min(r["loss"] for r in old_scores[ds] if r["activation"] == act) for act in NONLIN}
    print(f"{label}: best loss " + ", ".join(f"{NONLIN[a]} {v:.3f}" for a, v in best_of.items()))
    mats = {act: old_landscape(old_scores[ds], act) for act in NONLIN}
    values = np.concatenate([m[np.isfinite(m)] for m in mats.values()])
    vmin, vmax = values.min(), np.percentile(values, 90)
    fig, axes = plt.subplots(1, 4, figsize=(ps.FIG_WIDTH_IN, 1.75), sharey=True)
    for ax, act in zip(axes, NONLIN):
        im = ax.imshow(mats[act], origin="lower", aspect="auto", cmap=ps.LOSS_CMAP, vmin=vmin, vmax=vmax)
        ax.set_xticks(range(len(old_cfg.gains)), [f"{g:g}" for g in old_cfg.gains])
        ax.set_yticks(range(len(old_cfg.layers)), [str(d) for d in old_cfg.layers])
        ax.set_xlabel("Gain g")
        ax.set_title(f"{NONLIN[act]} (min {np.nanmin(mats[act]):.2f})")
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel("Depth D")
    fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02, label="Min. fit loss")
    fig.suptitle(label, x=0.02, ha="left", fontsize=ps.TITLE_SIZE, fontweight="bold")
    plt.show()

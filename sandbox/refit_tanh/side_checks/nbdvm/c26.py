def in_field_log_rate(maps, min_bins=6):
    chunks = []
    for row in maps.rates:
        y = np.asarray(row, float)
        y = y[np.isfinite(y) & (y > 0)]
        if y.size < min_bins:
            continue
        ref = float(np.percentile(y, 95))
        field = y[y > FIELD_THRESHOLD * ref]
        if not np.isfinite(ref) or ref <= 0 or field.size < min_bins:
            continue
        logv = np.log10(field)
        med = np.median(logv)
        scale = 1.4826 * np.median(np.abs(logv - med))
        if np.isfinite(scale) and scale >= 1e-4:
            chunks.append((logv - med) / scale)
    return np.concatenate(chunks) if chunks else np.array([])


def choose_model_examples(st, n=N_EXAMPLES):
    # Prefer multi-field model maps with typical coverage, so the traces resemble the data.
    cov_med = float(np.nanmedian(st["coverage"]))
    score = st["n_fields"] - 0.25 * np.abs(st["coverage"] - cov_med)
    order = np.argsort(score)[::-1]
    picked = [int(i) for i in order if st["n_fields"][i] >= 2][:n]
    return np.array(picked + [int(i) for i in order if int(i) not in picked][: n - len(picked)])


fig3_rows = []
for ds in ("ca1_bats", "rich2014"):                       # bats on top, rats below
    L = CHOSEN[ds]["longest"]
    d = dict(data_stats[ds][L]); d["log_activity"] = in_field_log_rate(data[ds][L])
    nets = []
    for net in model_fine[ds]:
        m = field_stats(net, min_bins=2)                   # fine maps: ignore 1-bin blips
        m["log_activity"] = in_field_log_rate(net); m["bin_m"] = float(net.bin_m)
        nets.append(m)
    fig3_rows.append(dict(dataset=ds, data=d, model=nets, data_maps=data[ds][L], model_maps=model_fine[ds][0],
                          data_idx=d["example_idx"], model_idx=choose_model_examples(nets[0])))

    # the numbers quoted in the text
    dc, mc = data_ci[ds][L], model_summary(nets)
    print(f"{CHOSEN[ds]['label']}, {L} m, data | model (fine maps, mean over {len(nets)} networks):")
    for k, name in (("n_fields", "mean # fields"), ("sd_n_fields", "s.d. # fields"), ("width", "mean field width (m)"),
                    ("coverage", "mean coverage")):
        print(f"  {name:21s} {fmt(dc[k], 3)} | {fmt(mc[k], 3)}")
    print(f"  {'half-width (m)':21s} {fmt(dc['half_width'], 3)} | {fmt(model_ci[ds][L]['half_width'], 3)}  (160 bins)")

def choose_data_examples(maps, st, n=N_EXAMPLES):
    # The maps with the largest (# fields x log10 peak rate), at most one direction per cell.
    score = st["n_fields"] * np.log10(np.clip(st["peaks"], 1e-3, None))
    order = np.argsort(score)[::-1]
    picked, used_cells = [], set()
    for i in order:
        if not np.isfinite(score[i]) or st["peaks"][i] < 1.0 or st["n_fields"][i] < 1:
            continue
        if maps.cell_id[i] in used_cells and len(picked) < n:
            continue
        picked.append(int(i)); used_cells.add(maps.cell_id[i])
        if len(picked) >= n:
            break
    for i in order:                      # fill up if fewer than n qualified
        if len(picked) >= n:
            break
        if int(i) not in picked:
            picked.append(int(i))
    return np.array(picked[:n], dtype=int)


data_stats = {ds: {} for ds in data}
for ds, tracks in data.items():
    for L, maps in sorted(tracks.items()):
        st = summarize(maps)
        st["example_idx"] = choose_data_examples(maps, st)
        data_stats[ds][L] = st

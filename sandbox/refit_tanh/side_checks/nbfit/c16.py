WIDTH_M_PATH = os.path.join(SCORES_DIR, "tanh_width_m_reevaluated_top20.pkl")
lengths = {ds: sorted(TARGETS[ds]["lengths"]) for ds in DATASETS}
data_width = {ds: {L: float(np.mean(TARGETS[ds]["lengths"][L]["widths"])) for L in lengths[ds]} for ds in DATASETS}


def width_m_loss(ds, per_length):
    # Same loss, but the width term is W1(width) / mean data width instead of W1(width / L).
    # per_length: [(L, loss, W1 of width / L)] for every track.
    return float(np.mean([loss + 0.35 * w * (L / data_width[ds][L] - 1.0) for L, loss, w in per_length]))


def from_row(ds, r):
    return width_m_loss(ds, [(L, r[f"loss_{L}m"], r[f"loss_width_{L}m"]) for L in lengths[ds]])


def from_parts(ds, parts):
    return width_m_loss(ds, [(int(round(p["length_m"])), p["loss"], p["loss_width"]) for p in parts])


def width_ratio(ds, parts):
    # Mean model field width / mean data field width, averaged over tracks.
    return float(np.mean([p["width_mean_m"] / data_width[ds][int(round(p["length_m"]))] for p in parts]))


def over_sets(fn, x):
    # Mean of fn(ds, parts) over the sets of networks of a re-evaluated configuration.
    return float(np.mean([fn(x["dataset"], parts) for _, parts in x["sets"]]))


# configuration of the scan whose widths match the data best (width term in metres only)
pure = {ds: min(scores[ds], key=lambda r: np.mean([r[f"loss_width_{L}m"] * L / data_width[ds][L] for L in lengths[ds]]))
        for ds in DATASETS}
if RECOMPUTE_REEVALUATION or not os.path.isfile(WIDTH_M_PATH):
    top_alt = {ds: sorted(scores[ds], key=lambda r: from_row(ds, r))[:TOP_K] for ds in DATASETS}
    reevaluated_alt = run_reevaluation(top_alt, 3000)
    reevaluated_pure = run_reevaluation({ds: [pure[ds]] for ds in DATASETS}, 4000)
    with open(WIDTH_M_PATH, "wb") as f:
        pickle.dump({"top": reevaluated_alt, "best_width": reevaluated_pure}, f)
else:
    with open(WIDTH_M_PATH, "rb") as f:
        blob = pickle.load(f)
    reevaluated_alt, reevaluated_pure = blob["top"], blob["best_width"]

for ds, label in DATASETS.items():
    alt = min([x for x in reevaluated_alt if x["dataset"] == ds], key=lambda x: over_sets(from_parts, x))
    print(f"{label}:")
    for name, x in (("paper loss ", best[ds]), ("width in m ", alt)):
        print(f"  {name} selects {describe(x['row'])}: loss {x['loss']:.3f}, with width in m "
              f"{over_sets(from_parts, x):.3f}, model/data field width {over_sets(width_ratio, x):.2f}; "
              + " ".join(f"{k[5:]} {v:.3f}" for k, v in x["terms"].items()))
    x = next(x for x in reevaluated_pure if x["dataset"] == ds)
    print(f"  best width match of the scan, {describe(x['row'])}: loss {x['loss']:.3f}, "
          f"model/data field width {over_sets(width_ratio, x):.2f}; "
          + " ".join(f"{k[5:]} {v:.3f}" for k, v in x["terms"].items()))

cfg = match_params.default_config()
print(f"phi {cfg.activations}\nD   {cfg.layers}\ng   {cfg.gains}\neta {cfg.etas}")
for ds, label in DATASETS.items():
    n = len(cfg.layers) * len(cfg.gains) * len(cfg.etas) * len(cfg.r_m[ds])
    print(f"{label}: R = {cfg.r_m[ds]} m; {n} configurations")

TARGETS = {ds: pickle.load(open(match_params.targets_path(ds), "rb")) for ds in DATASETS}

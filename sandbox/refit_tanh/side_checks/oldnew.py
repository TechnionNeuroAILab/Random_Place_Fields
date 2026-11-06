# Compare old and new fits on the longest track: W1 and KS of the unfitted statistics (gaps, in-field log rate).
import os, sys, numpy as np
from scipy.special import erf
from scipy.stats import wasserstein_distance, ks_2samp
os.chdir("/home/stefano/projects/RandomPlaceFields_Rich/code/notebooks")
D = "/tmp/claude-1003/-home-stefano-projects-RandomPlaceFields-Rich/8e15b63b-b3da-4e25-9452-70526fa1f78f/scratchpad/nbdvm"
ns = {}
for f in ("c02.py", "c06.py", "c10.py", "c14.py", "c16.py", "c20.py", "c28.py"):
    src = open(os.path.join(D, f)).read().replace("%matplotlib inline", "")
    exec(src, ns)
src = open(os.path.join(D, "c26.py")).read()
exec(src.split("fig3_rows = []")[0], ns)    # in_field_log_rate, choose_model_examples
OLD = {"rich2014": dict(layer=10, gain=2.0, eta=1.5, input_scale_m=1.5, act=np.tanh),
       "ca1_bats": dict(layer=8, gain=8.0, eta=1.5, input_scale_m=240.0, act=erf)}
NEW = {ds: dict(ns["CHOSEN"][ds], act=np.tanh) for ds in OLD}

def simulate(x_pos, L, cfg, rng):
    g = cfg["gain"]
    u = ns["sample_inputs"](x_pos, cfg["input_scale_m"], rng)
    x = ns["layer"](u, g * rng.standard_normal((2000, 256)) / np.sqrt(256), rng)
    for _ in range(2, cfg["layer"] + 1):
        x = ns["layer"](cfg["act"](x), ns["sparse_weights"](2000, 2000, g, rng), rng)
    rates = np.logaddexp(0.0, 5 * (x / g - cfg["eta"])) / 5
    return ns["RateMaps"](length_m=float(L), path="", x=x_pos, rates=rates.T, cell_id=np.arange(2000), direction=np.zeros(2000, int))

for ds, Lmax in (("rich2014", 48), ("ca1_bats", 200)):
    maps = ns["data"][ds][Lmax]
    d = ns["field_stats"](maps); d["log"] = ns["in_field_log_rate"](maps)
    xf = ns["track_positions"](maps.length_m, int(np.clip(maps.n_bins, 320, 1000)))
    for name, cfgs in (("old", OLD), ("new", NEW)):
        rng = np.random.default_rng(5)
        out = {k: [] for k in ("gaps", "log", "widths", "n_fields", "coverage")}
        for _ in range(8):
            net = simulate(xf, maps.length_m, cfgs[ds], rng)
            m = ns["field_stats"](net, min_bins=2)
            out["gaps"].append(m["gaps"]); out["widths"].append(m["widths"]); out["n_fields"].append(m["n_fields"])
            out["coverage"].append(m["coverage"]); out["log"].append(ns["in_field_log_rate"](net))
        m = {k: np.concatenate(v) for k, v in out.items()}
        line = f"{ds} {name}: "
        for k, dk in (("gaps", "gaps"), ("log", "log"), ("widths", "widths"), ("n_fields", "n_fields"), ("coverage", "coverage")):
            a, b = d[dk], m[k]
            line += f"{k}: W1 {wasserstein_distance(a, b):.3f} KS {ks_2samp(a, b).statistic:.3f} (data mean {np.mean(a):.3f}, model {np.mean(b):.3f}, med {np.median(a):.2f}/{np.median(b):.2f}); "
        print(line, flush=True)

# rats, 3 m: # fields with and without silent maps (bootstrap over cells)
maps = ns["data"]["rich2014"][3]
st = ns["data_stats"]["rich2014"][3]
active = st["n_fields"] > 0
rng = np.random.default_rng(0)
_, cell = np.unique(maps.cell_id, return_inverse=True)
rows = [np.flatnonzero(cell == c) for c in range(cell.max() + 1)]
for name, mask in (("all maps", np.ones_like(active)), ("active maps", active)):
    vals = []
    for _ in range(1000):
        idx = np.concatenate([rows[c] for c in rng.integers(len(rows), size=len(rows))])
        idx = idx[mask[idx]]
        vals.append(st["n_fields"][idx].mean())
    print(f"rats 3 m, {name} (n={mask.sum()}): mean # fields {st['n_fields'][mask].mean():.2f} "
          f"[{np.percentile(vals, 2.5):.2f}, {np.percentile(vals, 97.5):.2f}]")

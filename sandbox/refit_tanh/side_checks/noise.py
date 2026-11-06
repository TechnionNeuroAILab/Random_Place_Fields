# Repeat the 8-network re-evaluation of the top configurations with independent seeds.
import os, sys, pickle, csv
import numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, "/home/stefano/projects/RandomPlaceFields_Rich/code/ca1_analysis")
import match_params as mp, network_scan as ns
from model_kernel import input_correlation, rate_maps_from_preact
cfg = mp.default_config()
TARGETS = {ds: pickle.load(open(mp.targets_path(ds), "rb")) for ds in ("rich2014", "ca1_bats")}

def score(job):
    ds, (D, g, eta, R), seed = job
    rng = np.random.default_rng(seed)
    out = []
    for L, t in sorted(TARGETS[ds]["lengths"].items()):
        x = mp._track_x(t["length_m"], cfg.n_bins)
        rho0 = input_correlation(np.abs(x[:, None] - x[None, :]), t["length_m"], "rbf", R)
        rho0 = 0.5 * (rho0 + rho0.T)
        pres = [ns.all_layers_finite(rho0, D, g, "tanh", cfg, rng)[D] for _ in range(8)]
        st = mp.mean_stats([mp.summarize_maps(rate_maps_from_preact(x, p, t["length_m"], g, eta, cfg.beta)) for p in pres])
        out.append(mp.combine_losses(mp.score_against_length(st, t)))
    return ds, (D, g, eta, R), float(np.mean(out))

configs = {"rich2014": [(14, 2.0, 2.0, 3.0), (5, 2.0, 1.5, 0.75), (14, 3.0, 2.5, 24.0), (8, 2.0, 2.0, 1.5), (3, 3.0, 1.5, 0.75)],
           "ca1_bats": [(10, 8.0, 1.5, 480.0), (12, 8.0, 1.5, 3840.0), (12, 8.0, 1.5, 1920.0), (10, 8.0, 1.5, 960.0), (8, 12.0, 1.5, 480.0)]}
jobs = [(ds, c, 9000 + 37 * k + 1000 * i) for ds in configs for i, c in enumerate(configs[ds]) for k in range(6)]
with ProcessPoolExecutor(60) as pool:
    res = list(pool.map(score, jobs))
for ds in configs:
    for c in configs[ds]:
        v = np.array([r[2] for r in res if r[0] == ds and r[1] == c])
        print(ds, c, "mean %.3f sd %.3f" % (v.mean(), v.std(ddof=1)), np.round(v, 3))

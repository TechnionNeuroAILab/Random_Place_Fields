import sys, pickle, dataclasses, numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, "/home/stefano/projects/RandomPlaceFields_Rich/code/ca1_analysis")
import match_params as mp, network_scan as ns
from model_kernel import input_correlation, rate_maps_from_preact
TARGETS = {ds: pickle.load(open(mp.targets_path(ds), "rb")) for ds in ("rich2014", "ca1_bats")}

def score(job):
    ds, (D, g, eta, R), nb, seed = job
    cfg = dataclasses.replace(mp.default_config(), n_bins=nb)
    rng = np.random.default_rng(seed)
    losses, ratio, nf, terms = [], [], [], []
    for L, t in sorted(TARGETS[ds]["lengths"].items()):
        x = mp._track_x(t["length_m"], nb)
        rho0 = input_correlation(np.abs(x[:, None] - x[None, :]), t["length_m"], "rbf", R)
        pres = [ns.all_layers_finite(0.5 * (rho0 + rho0.T), D, g, "tanh", cfg, rng)[D] for _ in range(8)]
        st = mp.mean_stats([mp.summarize_maps(rate_maps_from_preact(x, p, t["length_m"], g, eta, cfg.beta)) for p in pres])
        parts = mp.score_against_length(st, t)
        losses.append(mp.combine_losses(parts)); terms.append(parts)
        ratio.append(np.mean(st["widths"]) / np.mean(t["widths"])); nf.append((np.mean(st["n_fields"]), np.mean(t["n_fields"])))
    tt = {k: np.mean([p[k] for p in terms]) for k in ("loss_rho", "loss_hw", "loss_nfields", "loss_width", "loss_coverage")}
    return ds, (D, g, eta, R), nb, float(np.mean(losses)), float(np.mean(ratio)), nf, tt

jobs = []
for c in [(10, 8.0, 1.5, 480.0), (6, 24.0, 2.0, 480.0), (8, 24.0, 2.0, 3840.0), (6, 16.0, 2.0, 120.0), (10, 12.0, 2.0, 3840.0), (8, 12.0, 2.0, 480.0)]:
    for nb in (160, 1000):
        jobs.append(("ca1_bats", c, nb, 777))
for c in [(14, 2.0, 2.0, 3.0), (5, 2.0, 1.5, 0.75)]:
    for nb in (160, 1000):
        jobs.append(("rich2014", c, nb, 777))
with ProcessPoolExecutor(len(jobs)) as pool:
    for ds, c, nb, loss, ratio, nf, tt in pool.map(score, jobs):
        print(ds, c, f"bins {nb}: loss {loss:.3f}  width model/data {ratio:.2f}  #fields per L (model,data) "
              + " ".join(f"{a:.1f}/{b:.1f}" for a, b in nf) + "  " + " ".join(f"{k[5:]} {v:.3f}" for k, v in tt.items()), flush=True)

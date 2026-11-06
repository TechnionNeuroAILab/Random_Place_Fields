"""Task 4: coarse tanh re-fit with the noise-matched pipeline (and the noise-free one on the same networks).

    python refit.py --dataset both --workers 40
Output: out/refit_<dataset>.csv, one row per (gain, R, depth, eta) and pipeline.
"""
import argparse
import csv
import pickle
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

from common import (CACHE, OUT, TrackSetup, brief, load_data_maps, load_processing, np, os, score,
                    simulate_preacts, soft_rate, summarize)
from match_params import mean_stats

GRID = {
    "rich2014": dict(gains=(1.0, 2.0, 3.0, 5.0), R=(0.75, 1.5, 3.0, 6.0),
                     layers=(2, 3, 4, 5, 6, 8, 10, 12, 14), etas=(0.5, 1.0, 1.5, 2.0, 2.5, 3.0)),
    "ca1_bats": dict(gains=(5.0, 8.0, 12.0, 16.0), R=(60.0, 120.0, 240.0, 480.0, 960.0),
                     layers=(4, 6, 8, 10, 12, 14), etas=(1.0, 1.5, 2.0, 2.5)),
}
N_SEEDS, N_RECORD = 3, 500
PIPES = ("clean", "noisy", "noisy_crit")


def job(p):
    ds, g, R, L = p["dataset"], p["gain"], p["R"], p["L"]
    grid = GRID[ds]
    with open(os.path.join(CACHE, "data_targets.pkl"), "rb") as f:
        targets = pickle.load(f)[ds][L]
    data = load_data_maps(ds)[L]
    setup = TrackSetup(ds, L, data, load_processing())
    nets = []
    for s in range(N_SEEDS):
        rng = np.random.default_rng(7919 * L + s)          # same draws for every (g, R): common random numbers
        nets.append(simulate_preacts(setup.x_sim, R, g, "tanh", max(grid["layers"]), rng, n_record=N_RECORD,
                                     layers=grid["layers"]))
    rows = []
    for D in grid["layers"]:
        for eta in grid["etas"]:
            stats = {k: [] for k in PIPES}
            for s, net in enumerate(nets):
                r = soft_rate(net[D], g, eta).T
                rng = np.random.default_rng(10007 * s + 13 * L)
                clean = setup.record(r, rng, noise=False)
                noisy = setup.record(r, rng)
                stats["clean"].append(summarize(clean))
                stats["noisy"].append(summarize(noisy))
                stats["noisy_crit"].append(summarize(noisy, criteria=True))
            for k in PIPES:
                st = mean_stats(stats[k])
                sc = score(st, targets["crit" if k.endswith("crit") else "all"])
                row = dict(dataset=ds, pipeline=k, gain=g, R=R, layer=D, eta=eta, L=L)
                row.update({f"{a}": sc[a] for a in ("loss", "loss_rho", "loss_hw", "loss_nfields", "loss_width",
                                                     "loss_coverage")})
                row.update(brief(st))
                rows.append(row)
    return p, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=("rich2014", "ca1_bats", "both"), default="both")
    ap.add_argument("--workers", type=int, default=40)
    args = ap.parse_args()
    names = ("rich2014", "ca1_bats") if args.dataset == "both" else (args.dataset,)
    work = []
    for ds in names:
        for L in sorted(load_data_maps(ds), reverse=True):
            for g in GRID[ds]["gains"]:
                for R in GRID[ds]["R"]:
                    work.append(dict(dataset=ds, gain=g, R=R, L=int(L)))
    rows = {ds: [] for ds in names}
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=min(args.workers, len(work))) as pool:
        futs = [pool.submit(job, p) for p in work]
        for k, fut in enumerate(as_completed(futs), 1):
            p, part = fut.result()
            rows[p["dataset"]].extend(part)
            print(f"{k}/{len(work)} {p} ({time.time() - t0:.0f}s)", flush=True)
    for ds in names:
        per_L = rows[ds]
        with open(os.path.join(OUT, f"refit_{ds}_per_length.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(per_L[0].keys()))
            w.writeheader()
            w.writerows(per_L)
        # average over track lengths, as in the paper's loss
        agg = {}
        for r in per_L:
            agg.setdefault((r["pipeline"], r["gain"], r["R"], r["layer"], r["eta"]), []).append(r)
        out = []
        for (pipe, g, R, D, eta), rs in agg.items():
            row = dict(dataset=ds, pipeline=pipe, gain=g, R=R, layer=D, eta=eta)
            for key in ("loss", "loss_rho", "loss_hw", "loss_nfields", "loss_width", "loss_coverage"):
                row[key] = float(np.nanmean([r[key] for r in rs]))
            for r in rs:
                row[f"loss_{r['L']}m"] = r["loss"]
                row[f"nf_mean_{r['L']}m"] = r["nf_mean"]
                row[f"nf_sd_{r['L']}m"] = r["nf_sd"]
                row[f"w_mean_{r['L']}m"] = r["w_mean"]
            out.append(row)
        out.sort(key=lambda r: (r["pipeline"], r["loss"]))
        with open(os.path.join(OUT, f"refit_{ds}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
            w.writeheader()
            w.writerows(out)
        print("wrote", os.path.join(OUT, f"refit_{ds}.csv"))


if __name__ == "__main__":
    main()

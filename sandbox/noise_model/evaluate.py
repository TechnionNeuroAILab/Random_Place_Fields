"""Task 3: noise-free vs noise-matched statistics and loss of given configurations, several networks each.

    python evaluate.py                       # the selected configurations of the paper
    python evaluate.py --newfit              # also the best tanh configurations of match_out/*_scores_tanh.csv
"""
import argparse
import csv
import pickle
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

from common import (CA1, CACHE, LONGEST, OUT, SELECTED, TrackSetup, as_target, load_data_maps, load_processing,
                    np, os, score, simulate_preacts, soft_rate, summarize, summarize_maps)
from load_data import RateMaps

KEYS = ("n_fields", "widths", "gaps", "coverage", "delta_m", "rho", "half_width_m")
VARIANTS = ("paper160", "clean", "noisy", "noisy_global", "noisy_peak", "noisy_dwell0.5", "noisy_dwell2",
            "noisy_od", "clean_crit", "noisy_crit", "noisy_peak_crit", "noisy_od_crit")


def slim(st):
    return {k: np.asarray(st[k]) for k in KEYS if k in st}


def job(p):
    ds, name, cfg, L, seed = p["dataset"], p["name"], p["cfg"], p["L"], p["seed"]
    data = load_data_maps(ds)[L]
    setup = TrackSetup(ds, L, data, load_processing())
    rng = np.random.default_rng(seed)
    act, g, D, eta, R = cfg["activation"], cfg["gain"], cfg["layer"], cfg["eta"], cfg["R"]
    out = {}
    # the paper's procedure: 160 bins on [0, L], noise-free soft-threshold maps
    x160 = (np.arange(160) + 0.5) * (data.length_m / 160)
    pre = simulate_preacts(x160, R, g, act, D, rng, layers=[D])[D]
    r = soft_rate(pre, g, eta).T
    out["paper160"] = slim(summarize_maps(RateMaps(float(data.length_m), "m", x160, r, np.arange(len(r)),
                                                   np.zeros(len(r), int))))
    # the same model on the data's positions, then recorded like the data
    pre = simulate_preacts(setup.x_sim, R, g, act, D, rng, layers=[D])[D]
    r = soft_rate(pre, g, eta).T
    rec = {
        "clean": setup.record(r, rng, noise=False),
        "noisy": setup.record(r, rng),
        "noisy_global": setup.record(r, rng, scale="global"),
        "noisy_peak": setup.record(r, rng, scale="peak"),
        "noisy_dwell0.5": setup.record(r, rng, dwell_factor=0.5),
        "noisy_dwell2": setup.record(r, rng, dwell_factor=2.0),
        "noisy_od": setup.record(r, rng, od_cv=1.0),
    }
    for k, maps in rec.items():
        out[k] = slim(summarize(maps))
    out["clean_crit"] = slim(summarize(rec["clean"], criteria=True))
    out["noisy_crit"] = slim(summarize(rec["noisy"], criteria=True))
    out["noisy_peak_crit"] = slim(summarize(rec["noisy_peak"], criteria=True))
    out["noisy_od_crit"] = slim(summarize(rec["noisy_od"], criteria=True))
    if L == LONGEST[ds] and (seed % 1000) // 100 == 0:
        out["examples"] = dict(x=data.x, clean=rec["clean"].rates[:40], noisy=rec["noisy"].rates[:40],
                               od=rec["noisy_od"].rates[:40])
    return p, out


def best_tanh(dataset):
    path = os.path.join(CA1, "match_out", f"{dataset}_scores_tanh.csv")
    if not os.path.isfile(path):
        return None
    with open(path, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["loss"] not in ("", "inf", "nan") and r["scale_mode"] == "rbf"]
    b = min(rows, key=lambda r: float(r["loss"]))
    return dict(activation="tanh", layer=int(b["layer"]), gain=float(b["gain"]), eta=float(b["eta"]),
                R=float(b["scale"])), os.path.getmtime(path)


def data_targets():
    targets = {}
    for ds in ("rich2014", "ca1_bats"):
        targets[ds] = {}
        for L, maps in load_data_maps(ds).items():
            targets[ds][L] = {"all": as_target(summarize(maps), maps), "crit": as_target(summarize(maps, True), maps)}
    return targets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--newfit", action="store_true")
    ap.add_argument("--n-nets", type=int, default=6)
    ap.add_argument("--workers", type=int, default=40)
    ap.add_argument("--tag", default="selected")
    args = ap.parse_args()

    configs = [(ds, "selected", cfg) for ds, cfg in SELECTED.items()]
    if args.newfit:
        configs = []
        for ds in ("rich2014", "ca1_bats"):
            b = best_tanh(ds)
            if b:
                print(ds, "new tanh fit", b[0], "csv time", time.ctime(b[1]))
                configs.append((ds, "newfit_tanh", b[0]))
    targets = data_targets()
    with open(os.path.join(CACHE, "data_targets.pkl"), "wb") as f:
        pickle.dump(targets, f)

    work = []
    for ci, (ds, name, cfg) in enumerate(configs):
        for li, L in enumerate(sorted(load_data_maps(ds))):
            for s in range(args.n_nets):
                work.append(dict(dataset=ds, name=name, cfg=cfg, L=int(L), seed=1000 * ci + 100 * s + li))
    results = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=min(args.workers, len(work))) as pool:
        futs = [pool.submit(job, p) for p in work]
        for k, fut in enumerate(as_completed(futs), 1):
            p, out = fut.result()
            for v in VARIANTS:
                tgt = targets[p["dataset"]][p["L"]]["crit" if v.endswith("crit") else "all"]
                out[v]["score"] = score(out[v], tgt)
            results.append((p, out))
            print(f"{k}/{len(work)} {p['dataset']} {p['name']} L={p['L']} seed={p['seed']} "
                  f"loss paper {out['paper160']['score']['loss']:.3f} noisy {out['noisy']['score']['loss']:.3f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    with open(os.path.join(OUT, f"eval_{args.tag}.pkl"), "wb") as f:
        pickle.dump(dict(configs=configs, results=results, variants=VARIANTS), f)


if __name__ == "__main__":
    main()

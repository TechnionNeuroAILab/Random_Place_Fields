TOP_K = 20                # configurations re-scored per dataset
N_SETS, SET_SIZE = 4, 8   # 32 fresh networks per track length, scored in 4 sets of 8
REEVAL_PATH = os.path.join(SCORES_DIR, "tanh_reevaluated_top20.pkl")


def score_set(ds, r, rng):
    # Loss of one configuration with SET_SIZE fresh networks per track, and the loss terms of every track.
    g, D, eta, scale = float(r["gain"]), int(r["layer"]), float(r["eta"]), float(r["scale"])
    parts_all = []
    for L, t in sorted(TARGETS[ds]["lengths"].items()):
        x = match_params._track_x(t["length_m"], cfg.n_bins)
        rho0 = input_correlation(np.abs(x[:, None] - x[None, :]), t["length_m"], r["scale_mode"], scale)
        rho0 = 0.5 * (rho0 + rho0.T)
        # layer D of SET_SIZE independent networks, simulated exactly as in the scan
        pres = [network_scan.all_layers_finite(rho0, D, g, r["activation"], cfg, rng)[D] for _ in range(SET_SIZE)]
        stats = match_params.mean_stats([match_params.summarize_maps(
            rate_maps_from_preact(x, p, t["length_m"], g, eta, cfg.beta)) for p in pres])
        parts = match_params.score_against_length(stats, t)
        parts["loss"] = match_params.combine_losses(parts)
        parts["length_m"] = t["length_m"]
        parts["width_mean_m"] = float(np.mean(stats["widths"]))
        parts_all.append(parts)
    return float(np.mean([p["loss"] for p in parts_all])), parts_all


def reevaluate(job):
    # Loss of one scan configuration over N_SETS sets of fresh networks: mean, s.e.m. and every set.
    ds, r, seed = job
    rng = np.random.default_rng(seed)
    with threadpool_limits(1):                        # one BLAS thread per worker process
        sets = [score_set(ds, r, rng) for _ in range(N_SETS)]
    losses = np.array([loss for loss, _ in sets])
    terms = {k: float(np.mean([np.nanmean([p[k] for p in parts]) for _, parts in sets])) for k in LOSS_TERMS}
    return dict(dataset=ds, row=r, loss=float(losses.mean()), sem=float(losses.std(ddof=1) / np.sqrt(N_SETS)),
                terms=terms, sets=sets)


def run_reevaluation(top, seed0):
    # Re-score the configurations top[ds] of each dataset; seeds seed0 + rank.
    jobs = [(ds, r, seed0 + i) for ds in DATASETS for i, r in enumerate(top[ds])]
    # "fork": the workers inherit the functions and TARGETS defined in this notebook
    with ProcessPoolExecutor(max_workers=min(len(jobs), 40),
                             mp_context=multiprocessing.get_context("fork")) as pool:
        return list(pool.map(reevaluate, jobs))


if RECOMPUTE_REEVALUATION or not os.path.isfile(REEVAL_PATH):
    reevaluated = run_reevaluation({ds: scores[ds][:TOP_K] for ds in DATASETS}, 2000)
    with open(REEVAL_PATH, "wb") as f:
        pickle.dump(reevaluated, f)
else:
    with open(REEVAL_PATH, "rb") as f:
        reevaluated = pickle.load(f)

print(f"{len(reevaluated)} re-evaluated configurations")

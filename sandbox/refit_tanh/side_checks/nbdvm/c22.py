def pool(nets, length_m, x):
    # One RateMaps with the units of several networks.
    n = sum(net.n_maps for net in nets)
    return RateMaps(length_m=float(length_m), path="network", x=x, rates=np.vstack([net.rates for net in nets]),
                    cell_id=np.arange(n), direction=np.zeros(n, dtype=int))


model_stats, model_nets, model_fine = {}, {}, {}
for ds in ("rich2014", "ca1_bats"):
    cfg = CHOSEN[ds]
    rng = np.random.default_rng(cfg["seed"])
    model_stats[ds], model_nets[ds] = {}, {}
    for L, maps in sorted(data[ds].items()):
        x = track_positions(maps.length_m, N_MODEL_BINS)
        nets = [simulate_network(x, maps.length_m, cfg, rng) for _ in range(N_NETWORKS)]
        model_nets[ds][L] = [summarize(net) for net in nets]           # one summary per network, for the CIs
        model_stats[ds][L] = summarize(pool(nets, maps.length_m, x))   # all networks pooled
        if L == cfg["longest"]:
            x_fine = track_positions(maps.length_m, int(np.clip(maps.n_bins, 320, 1000)))
            model_fine[ds] = [simulate_network(x_fine, maps.length_m, cfg, rng) for _ in range(N_NETWORKS)]

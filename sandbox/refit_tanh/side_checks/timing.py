import os, sys, time
sys.path.insert(0, "/home/stefano/projects/RandomPlaceFields_Rich/code/ca1_analysis")
import match_params as mp, network_scan as ns
cfg = mp.SweepConfig(activations=("tanh",), gains=(5.0,), layers=(1,2,3,4,5,6,8,10,12,14,16),
                     etas=(0.5,1.0,1.5,2.0,2.5,3.0), scale_modes=("rbf",), n_neurons=256, n_bins=160, n_seeds=2)
for ds in ("rich2014", "ca1_bats"):
    t0 = time.time()
    rows = ns.eval_activation_gain({"activation": "tanh", "gain": 5.0, "cfg": cfg, "targets_path": mp.targets_path(ds),
                                    "r_grid": (1.5,) if ds == "rich2014" else (60.0,), "seed": 1})
    print(ds, len(rows), time.time() - t0, flush=True)

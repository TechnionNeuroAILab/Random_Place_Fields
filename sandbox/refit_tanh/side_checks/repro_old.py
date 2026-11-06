import sys, pandas as pd
sys.path.insert(0, "/home/stefano/projects/RandomPlaceFields_Rich/code/ca1_analysis")
import network_scan as ns, match_params as mp
cfg = mp.nonlinearity_config()
rows = ns.eval_activation_gain({"activation": "erf", "gain": 3.0, "cfg": cfg, "targets_path": mp.targets_path("ca1_bats"),
                                "r_grid": cfg.r_m["ca1_bats"], "seed": 17 + 100 * 1 + 2})
new = pd.DataFrame(rows)
old = pd.read_csv("/home/stefano/projects/RandomPlaceFields_Rich/code/ca1_analysis/match_out/ca1_bats_scores_finite_all.csv")
old = old[(old.activation == "erf") & (old.gain == 3.0)]
m = old.merge(new, on=["layer", "eta", "scale_mode", "scale"])
print(len(new), len(old), len(m), "max |diff| loss:", (m.loss_x - m.loss_y).abs().max())

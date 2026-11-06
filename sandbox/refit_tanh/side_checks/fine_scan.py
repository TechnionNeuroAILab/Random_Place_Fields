# Side analysis: the same scan, with model maps on 1000 bins (close to the data resolution) instead of 160.
import os, sys, dataclasses
sys.path.insert(0, "/home/stefano/projects/RandomPlaceFields_Rich/code/ca1_analysis")
import network_scan as ns, match_params as mp
HERE = os.path.dirname(os.path.abspath(__file__))
ns.scores_path = lambda ds, scan="tanh": os.path.join(HERE, f"{ds}_scores_{scan}.csv")
cfg = dataclasses.replace(mp.default_config(), n_bins=1000, name="tanh_fine1000")
if __name__ == "__main__":
    ns.run(sys.argv[1], 8, cfg)

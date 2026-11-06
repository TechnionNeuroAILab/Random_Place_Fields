FIELD_THRESHOLD = 0.2      # field = contiguous bins above 20% of the map's maximum
BETA = 5.0                 # softness of the rate nonlinearity
N_HIDDEN = 2000            # units per layer
Q_CONN = 0.1               # connection probability of the hidden layers
M_INPUT = 256              # sensory input channels
SIGMA_B = 0.10             # bias standard deviation
N_NETWORKS = 8             # independent networks per track length (8 x 2000 recorded units)
N_MODEL_BINS = 160         # spatial bins of the model maps used for the statistics
N_EXAMPLES = 3             # example maps per panel
N_BOOT = 1000              # resamples of the cells for the 95% intervals of the data

SCAN = default_config()    # grid of the scan, for the loss landscapes of S2c and S3c

CHOSEN = {
    "rich2014": dict(label="Rats", layer=5, gain=2.0, eta=1.5, input_scale_m=0.75,
                     longest=48, seed=17, fig="fig_s2"),
    "ca1_bats": dict(label="Bats", layer=10, gain=8.0, eta=1.5, input_scale_m=480.0,
                     longest=200, seed=23, fig="fig_s3"),
}

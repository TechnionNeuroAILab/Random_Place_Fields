%matplotlib inline
import os
import sys
import csv
import pickle
import subprocess
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from threadpoolctl import threadpool_limits

CODE_DIR = os.path.abspath("..")
ANALYSIS_DIR = os.path.join(CODE_DIR, "ca1_analysis")
sys.path.insert(0, CODE_DIR)
sys.path.insert(0, ANALYSIS_DIR)
import paper_style as ps
from paper_style import plt
import match_params                   # parameter grid, data targets, loss
import network_scan                   # simulation of the network
from model_kernel import input_correlation, rate_maps_from_preact

ps.apply()

RECOMPUTE_SCAN = False            # rerun the scan of both datasets (about 5 minutes on 16 cores)
RECOMPUTE_REEVALUATION = False    # re-score the 20 best configurations (a few minutes on 40 cores);
                                  # also done when the cached file is missing

SCORES_DIR = os.path.join(ANALYSIS_DIR, "match_out")
DATASETS = {"rich2014": "Rats", "ca1_bats": "Bats"}
LOSS_TERMS = ("loss_rho", "loss_hw", "loss_nfields", "loss_width", "loss_coverage")

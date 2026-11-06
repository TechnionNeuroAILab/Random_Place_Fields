%matplotlib inline
import os
import sys
import csv
import pickle

import numpy as np
import scipy.sparse as sp
from scipy import stats
from matplotlib.lines import Line2D

CODE_DIR = os.path.abspath("..")
sys.path.insert(0, CODE_DIR)
sys.path.insert(0, os.path.join(CODE_DIR, "ca1_analysis"))
import paper_style as ps
from paper_style import plt
from load_data import RateMaps, load_all_tunnels, project_root          # bats
from load_rich2014 import load_all_sessions, maps_by_track_length       # rats
from match_params import score_against_length, combine_losses, targets_path, default_config, nonlinearity_config

ps.apply()

OUT_DIR = os.path.join("output", "fig3")
os.makedirs(OUT_DIR, exist_ok=True)
SCORES_DIR = os.path.join(CODE_DIR, "ca1_analysis", "match_out")   # results of the parameter scan

"""Generate minimal Figure 3 for the place-fields paper."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from main import Fig3Config, plot_fig3_minimal

if __name__ == "__main__":
    plot_fig3_minimal(Fig3Config())

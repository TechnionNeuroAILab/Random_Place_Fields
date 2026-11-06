"""Rate maps of CA1 cells of rats on a linear track (Rich et al. 2014, CRCNS hc-31).

Reads ``data/data_science/resSave.mat``. Sessions 4-8 are the five rats of the
paper. In the first run the track was extended three times, so each rat has
rate maps on tracks of 3, 10, 22 and 48 m (the first four sub-epochs).

    python code/ca1_analysis/load_rich2014.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from download_rich2014 import ensure_resSave, ressave_path
from load_data import RateMaps

VALID_SESSIONS = (4, 5, 6, 7, 8)
NOMINAL_LENGTHS_M = (3, 10, 22, 48)


def _scalar(x):
    a = np.squeeze(np.asarray(x))
    return a.item() if a.shape == () else a


def pyramidal_mask(id_table: np.ndarray) -> np.ndarray:
    """Cells classified as pyramidal (ID 0, 1 or 2) in every epoch; interneurons and NaN are excluded."""
    ids = np.asarray(id_table, dtype=float)
    return np.all(np.isfinite(ids) & (ids <= 2), axis=1)


def _subepoch_maps(rec, subep: int, valid: np.ndarray, animal: str, units_per_cm: float) -> RateMaps:
    """Both running directions of every pyramidal cell in one sub-epoch."""
    rows, cell_ids, directions = [], [], []
    x = None
    for cell in np.flatnonzero(valid):
        info = rec["rateMapInfoC"][cell, subep]
        if info.size == 0:
            continue
        info = info[0, 0]
        rate = np.asarray(info["rateMap"], dtype=float)[:, 0, :]     # (bins, direction)
        if x is None:
            # positions are stored in inches (units_per_cm = 1/2.54)
            x = np.asarray(info["xcentre"], dtype=float).ravel() / units_per_cm / 100.0
        for d in range(rate.shape[1]):
            rows.append(rate[:, d])
            cell_ids.append(f"{animal}_{int(cell)}")
            directions.append(d)
    return RateMaps(length_m=float(NOMINAL_LENGTHS_M[subep]), path="", x=x, rates=np.vstack(rows),
                    cell_id=np.asarray(cell_ids), direction=np.asarray(directions, dtype=int))


def load_all_sessions(root: str | None = None, download: bool = True) -> dict[int, dict[int, RateMaps]]:
    """{session: {sub-epoch: RateMaps}} for the five rats."""
    from scipy.io import loadmat

    path = ensure_resSave(root) if download else ressave_path(root)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Missing {path}. Run download_rich2014.py first.")
    store = loadmat(path, squeeze_me=False, struct_as_record=True)["resSave"][0]
    sessions = {}
    for idx in VALID_SESSIONS:
        rec = store[idx]
        pos0 = rec["posMaze"][0, 0]
        animal = str(_scalar(pos0["animal"]))
        valid = pyramidal_mask(rec["ID"])
        sessions[idx] = {subep: _subepoch_maps(rec, subep, valid, animal, float(_scalar(pos0["unitsPerCm"])))
                         for subep in range(len(NOMINAL_LENGTHS_M))}
        print(f"session {idx} ({animal}): {int(valid.sum())} pyramidal cells")
    return sessions


def _pool(maps_list: list[RateMaps], length_m: float) -> RateMaps:
    """Interpolate the maps of all rats onto one grid spanning [0, length_m]."""
    n_bins = int(np.median([m.n_bins for m in maps_list]))
    x = np.linspace(0.0, float(length_m), n_bins)
    rows, cells, dirs = [], [], []
    for maps in maps_list:
        x_src = maps.x - maps.x[0]
        x_src = x_src * (length_m / x_src[-1])
        for i in range(maps.n_maps):
            rows.append(np.interp(x, x_src, maps.rates[i], left=np.nan, right=np.nan))
            cells.append(maps.cell_id[i])
            dirs.append(int(maps.direction[i]))
    return RateMaps(length_m=float(length_m), path="pooled", x=x, rates=np.vstack(rows),
                    cell_id=np.asarray(cells), direction=np.asarray(dirs, dtype=int))


def maps_by_track_length(sessions: dict[int, dict[int, RateMaps]]) -> dict[int, RateMaps]:
    """Pool the rats; keys are the track lengths 3, 10, 22, 48 m."""
    return {L: _pool([s[subep] for s in sessions.values()], L) for subep, L in enumerate(NOMINAL_LENGTHS_M)}


if __name__ == "__main__":
    for L, maps in maps_by_track_length(load_all_sessions(download=False)).items():
        print(f"{L:3d} m: {maps.n_maps} maps x {maps.n_bins} bins, bin = {maps.bin_m * 100:.1f} cm")

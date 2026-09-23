"""Load Rich et al. 2014 CRCNS hc-31 ``resSave.mat`` into RateMaps.

Sessions 4–8 (0-based) are the five rats in the paper. RUN1 has four subepochs
as the 48 m track is extended (nominal lengths 3, 10, 22, 48 m); a fifth column
is RUN2 on the full track.

    python code/data_analsys/load_rich2014.py
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass, field
from typing import Any

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from download_rich2014 import ensure_resSave, ressave_path
from load_data import RateMaps, project_root

VALID_SESSIONS = (4, 5, 6, 7, 8)
NOMINAL_LENGTHS_M = (3, 10, 22, 48)  # RUN1 subepochs; paper Methods
EPOCH_LABELS = ("Sleep1", "Run1", "Run2", "Run3")
SUBEPOCH_LABELS = ("3 m", "10 m", "22 m", "48 m", "RUN2")


def _scalar(x: Any) -> Any:
    a = np.asarray(x)
    if a.size == 0:
        return None
    a = np.squeeze(a)
    if a.shape == ():
        val = a.item()
        if isinstance(val, bytes):
            return val.decode("utf-8", errors="replace")
        return val
    if a.dtype.kind in "SU" and a.size == 1:
        return str(a.ravel()[0])
    return a


def to_meters(pos_raw: np.ndarray, units_per_cm: float) -> np.ndarray:
    """Linearized position in the file is inches (units_per_cm = 1/2.54)."""
    return np.asarray(pos_raw, dtype=float) / float(units_per_cm) / 100.0


def valid_pyramidal_mask(id_table: np.ndarray) -> np.ndarray:
    """Keep cells with ID in {0,1,2} on every epoch (exclude interneurons / NaN)."""
    id_arr = np.asarray(id_table, dtype=float)
    if id_arr.ndim == 1:
        id_arr = id_arr[:, None]
    return np.all(np.isfinite(id_arr) & (id_arr <= 2), axis=1)


@dataclass
class RichSession:
    index: int
    animal: str
    units_per_cm: float
    units_per_second: float
    id_table: np.ndarray
    valid: np.ndarray
    pos_maze: list[np.ndarray]
    pos_lin: list[np.ndarray]
    sect_int: np.ndarray
    sect_ext_m: np.ndarray
    timestamps: np.ndarray  # object (n_cells, 4)
    rates_by_subep: dict[int, RateMaps]
    num_field_novel: np.ndarray
    extras: dict[str, Any] = field(default_factory=dict)


def _load_resSave(path: str) -> np.ndarray:
    from scipy.io import loadmat

    data = loadmat(path, squeeze_me=False, struct_as_record=True)
    return data["resSave"][0]


def _rate_maps_for_subepoch(rec: np.void, subep: int, valid: np.ndarray, animal: str, units_per_cm: float) -> RateMaps:
    rinfo = rec["rateMapInfoC"]
    n_cells = rinfo.shape[0]
    rows = []
    cell_ids = []
    directions = []
    x_m = None
    for cell in np.flatnonzero(valid):
        info = rinfo[cell, subep]
        if info.size == 0:
            continue
        info = info[0, 0] if info.shape == (1, 1) else info
        rate = np.asarray(info["rateMap"], dtype=float)
        if rate.ndim == 3:
            rate = rate[:, 0, :]
        elif rate.ndim == 2 and rate.shape[1] == 2:
            pass
        else:
            rate = np.atleast_2d(np.squeeze(rate))
            if rate.shape[0] == 2 and rate.shape[1] != 2:
                rate = rate.T
        xc = np.asarray(info["xcentre"], dtype=float).ravel()
        x_this = to_meters(xc, units_per_cm)
        if x_m is None:
            x_m = x_this
        n_dir = rate.shape[1] if rate.ndim == 2 else 1
        for d in range(n_dir):
            y = rate[:, d] if rate.ndim == 2 else rate.ravel()
            if y.size != x_this.size:
                n = min(y.size, x_this.size)
                y = y[:n]
                if x_m is not None and x_m.size != n:
                    x_m = x_this[:n]
            rows.append(y)
            cell_ids.append(f"{animal}_{int(cell)}")
            directions.append(d)
    if not rows:
        raise RuntimeError(f"No rate maps for {animal} subepoch {subep}")
    n_bins = int(np.median([r.size for r in rows]))
    keep_rows, keep_cells, keep_dirs = [], [], []
    for y, cid, d in zip(rows, cell_ids, directions):
        if y.size == n_bins:
            keep_rows.append(y)
            keep_cells.append(cid)
            keep_dirs.append(d)
    rates = np.vstack(keep_rows).astype(float)
    rates[~np.isfinite(rates)] = np.nan
    if x_m is None or x_m.size != n_bins:
        x_m = np.linspace(0.0, float(NOMINAL_LENGTHS_M[min(subep, 3)]), n_bins)
    else:
        x_m = x_m[:n_bins]
    length_m = float(NOMINAL_LENGTHS_M[subep]) if subep < 4 else 48.0
    return RateMaps(
        length_m=length_m,
        path="",
        x=np.asarray(x_m, dtype=float),
        rates=rates,
        cell_id=np.asarray(keep_cells),
        direction=np.asarray(keep_dirs, dtype=int),
        source_name=f"{animal}.rateMapInfoC[:,{subep}]",
    )


def load_session(rec: np.void, index: int) -> RichSession:
    pos0 = rec["posMaze"][0, 0]
    animal = str(_scalar(pos0["animal"]))
    units_per_cm = float(_scalar(pos0["unitsPerCm"]))
    units_per_second = float(_scalar(pos0["unitsPerSecond"]))
    id_table = np.asarray(rec["ID"], dtype=float)
    valid = valid_pyramidal_mask(id_table)

    pos_maze = []
    pos_lin = []
    n_runs = rec["posMaze"].shape[1]
    for run in range(n_runs):
        pos_maze.append(np.asarray(rec["posMaze"][0, run]["data"], dtype=float))
        pos_lin.append(np.asarray(rec["posMazeLin"][0, run]["data"], dtype=float))

    ts = rec["spEpochSep"]["timeStamps"]
    n_cells, n_epochs = ts.shape
    timestamps = np.empty((n_cells, n_epochs), dtype=object)
    for i in range(n_cells):
        for j in range(n_epochs):
            timestamps[i, j] = np.asarray(ts[i, j], dtype=float).ravel()

    n_sub = rec["rateMapInfoC"].shape[1]
    rates_by_subep = {}
    for subep in range(n_sub):
        rates_by_subep[subep] = _rate_maps_for_subepoch(rec, subep, valid, animal, units_per_cm)

    nf = np.asarray(rec["numFieldNovel"], dtype=float).ravel()
    sect_ext = to_meters(np.asarray(rec["sectExt"], dtype=float), units_per_cm)
    return RichSession(
        index=index,
        animal=animal,
        units_per_cm=units_per_cm,
        units_per_second=units_per_second,
        id_table=id_table,
        valid=valid,
        pos_maze=pos_maze,
        pos_lin=pos_lin,
        sect_int=np.asarray(rec["sectInt"], dtype=float),
        sect_ext_m=sect_ext,
        timestamps=timestamps,
        rates_by_subep=rates_by_subep,
        num_field_novel=nf,
        extras={"rec": rec},
    )


def load_all_sessions(root: str | None = None, download: bool = True) -> dict[int, RichSession]:
    path = ressave_path(root)
    if download:
        path = ensure_resSave(root)
    elif not os.path.isfile(path):
        raise FileNotFoundError(f"Missing {path}. Run download_rich2014.py first.")
    print(f"Loading {path}")
    store = _load_resSave(path)
    out: dict[int, RichSession] = {}
    for idx in VALID_SESSIONS:
        rec = store[idx]
        if rec["rateMapInfoC"].size == 0:
            continue
        session = load_session(rec, idx)
        print(
            f"  session {idx} {session.animal}: "
            f"{int(session.valid.sum())} pyramidal cells, "
            f"subepochs {sorted(session.rates_by_subep)}"
        )
        out[idx] = session
    return out


def _align_maps(maps_list: list[RateMaps], length_m: float) -> RateMaps:
    n_bins = int(np.median([m.n_bins for m in maps_list]))
    x = np.linspace(0.0, float(length_m), n_bins)
    rows, cells, dirs = [], [], []
    for maps in maps_list:
        x_src = maps.x - maps.x[0]
        span = x_src[-1] if x_src.size > 1 else length_m
        if span <= 0:
            span = length_m
        x_src = x_src * (length_m / span)
        for i in range(maps.n_maps):
            y = np.interp(x, x_src, maps.rates[i], left=np.nan, right=np.nan)
            rows.append(y)
            cells.append(maps.cell_id[i])
            dirs.append(int(maps.direction[i]))
    rates = np.vstack(rows)
    rates[~np.isfinite(rates)] = np.nan
    return RateMaps(
        length_m=float(length_m),
        path="pooled",
        x=x,
        rates=rates,
        cell_id=np.asarray(cells),
        direction=np.asarray(dirs, dtype=int),
        source_name=f"pooled {length_m:.0f} m",
    )


def maps_by_track_length(sessions: dict[int, RichSession]) -> dict[int, RateMaps]:
    """Pool animals; keys are nominal RUN1 lengths 3, 10, 22, 48 m."""
    grouped: dict[int, list[RateMaps]] = {L: [] for L in NOMINAL_LENGTHS_M}
    for session in sessions.values():
        for subep, L in enumerate(NOMINAL_LENGTHS_M):
            if subep in session.rates_by_subep:
                grouped[L].append(session.rates_by_subep[subep])
    return {L: _align_maps(maps, L) for L, maps in grouped.items() if maps}


def speed_cm_s(pos: np.ndarray, units_per_cm: float, units_per_second: float) -> np.ndarray:
    """Column 4 of pos*.data is velocity in position-units per timestamp-unit."""
    return pos[:, 3] * (units_per_second / units_per_cm)


def main() -> None:
    parser = argparse.ArgumentParser(description="Load / inspect Rich 2014 resSave.mat")
    parser.add_argument("--root", type=str, default="")
    parser.add_argument("--no-download", action="store_true")
    args = parser.parse_args()
    root = os.path.abspath(args.root) if args.root else None
    sessions = load_all_sessions(root=root, download=not args.no_download)
    pooled = maps_by_track_length(sessions)
    for L, maps in pooled.items():
        print(f"{L:3.0f} m: {maps.n_maps} maps × {maps.n_bins} bins, bin={maps.bin_m*100:.1f} cm")


if __name__ == "__main__":
    main()

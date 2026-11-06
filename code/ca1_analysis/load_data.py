"""Rate maps of CA1 cells of bats flying in long tunnels (Maimon et al. 2026).

The files ``CA1_bats_{130,180,200}m_linear.mat`` are expected in
``data/data_nature/`` (or directly in ``data/``). Each file holds a struct array
``cells``; every cell has one rate map (PSTH) per flight direction.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

TUNNEL_FILES = {
    130: "CA1_bats_130m_linear.mat",
    180: "CA1_bats_180m_linear.mat",
    200: "CA1_bats_200m_linear.mat",
}


def project_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


@dataclass
class RateMaps:
    """Rate maps of one track: ``rates`` is (n_maps, n_bins), ``x`` the bin centres in metres.

    A map is one cell in one running direction; ``cell_id`` and ``direction`` label the rows.
    """

    length_m: float
    path: str
    x: np.ndarray
    rates: np.ndarray
    cell_id: np.ndarray
    direction: np.ndarray

    @property
    def n_maps(self) -> int:
        return int(self.rates.shape[0])

    @property
    def n_bins(self) -> int:
        return int(self.rates.shape[1])

    @property
    def bin_m(self) -> float:
        return float(np.median(np.diff(self.x)))


def load_tunnel(path: str, length_m: float) -> RateMaps:
    """Rate maps of one tunnel. Cells flagged ``remove`` in the file are skipped.

    Bins with too little occupancy are NaN in the file and stay NaN.
    """
    from scipy.io import loadmat

    cells = np.atleast_1d(loadmat(path, squeeze_me=True, struct_as_record=False)["cells"])
    rates, cell_ids, directions = [], [], []
    x = None
    for cell in cells:
        if float(getattr(cell.details, "remove", 0)) != 0:
            continue
        fr = cell.FR_map_final
        for d, name in enumerate(sorted(k for k in fr._fieldnames if k.lower().startswith("dir"))):
            dmap = getattr(fr, name)
            psth = np.atleast_1d(np.asarray(dmap.PSTH, dtype=float))
            if psth.size < 30:          # no map for this direction
                continue
            rates.append(psth)
            cell_ids.append(cell.details.cell_ID)
            directions.append(d)
            if x is None:
                x = np.asarray(dmap.bin_centers, dtype=float)
    return RateMaps(length_m=float(length_m), path=path, x=x, rates=np.vstack(rates),
                    cell_id=np.asarray(cell_ids), direction=np.asarray(directions, dtype=int))


def tunnel_paths(root: str | None = None) -> dict[int, str]:
    data = os.path.join(root or project_root(), "data")
    found = {}
    for length, name in TUNNEL_FILES.items():
        for folder in (os.path.join(data, "data_nature"), data):
            if os.path.isfile(os.path.join(folder, name)):
                found[length] = os.path.join(folder, name)
                break
    return found


def load_all_tunnels(root: str | None = None) -> dict[int, RateMaps]:
    """{tunnel length (m): RateMaps} for the three bat tunnels."""
    paths = tunnel_paths(root)
    if not paths:
        raise FileNotFoundError("No CA1_bats_*m_linear.mat files in data/data_nature/ (see code/README.md).")
    return {length: load_tunnel(path, length) for length, path in sorted(paths.items())}

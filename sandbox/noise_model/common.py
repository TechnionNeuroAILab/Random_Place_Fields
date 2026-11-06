"""Shared pieces of the noise-matched model study (sandbox, read-only use of code/ca1_analysis)."""
from __future__ import annotations

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import pickle

import numpy as np
import scipy.sparse as sp
from scipy.special import erf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
CA1 = os.path.join(ROOT, "code", "ca1_analysis")
sys.path.insert(0, CA1)
sys.path.insert(0, os.path.join(ROOT, "code"))

from analysis import collect_field_stats, field_runs, half_correlation_width, population_correlation_profile  # noqa: E402
from load_data import RateMaps, load_all_tunnels  # noqa: E402
from match_params import FIELD_THRESHOLD, combine_losses, rho_on_frac, score_against_length, summarize_maps  # noqa: E402

CACHE = os.path.join(HERE, "cache")
OUT = os.path.join(HERE, "out")
os.makedirs(CACHE, exist_ok=True)
os.makedirs(OUT, exist_ok=True)

N_HIDDEN, Q_CONN, M_INPUT, SIGMA_B, BETA = 2000, 0.1, 256, 0.10, 5.0

# smoothing kernels measured from isolated single-spike bumps in the stored maps (data_processing.py)
RAT_KERNEL = dict(n_taps=12, sigma_bins=4.24)     # 2.54-cm bins, sum-normalisation irrelevant (ratio)
BAT_KERNEL = dict(n_taps=14, sigma_bins=2.32)     # 20-cm bins (paper: sigma = 2.5 bins)
RAT_OCC_KERNEL_SUM = 1.30                          # stored occMap = raw dwell (*) kernel with sum 1.30

SELECTED = {
    "rich2014": dict(activation="tanh", layer=10, gain=2.0, eta=1.5, R=1.5),
    "ca1_bats": dict(activation="erf", layer=8, gain=8.0, eta=1.5, R=240.0),
}
LABEL = {"rich2014": "Rats", "ca1_bats": "Bats"}
LONGEST = {"rich2014": 48, "ca1_bats": 200}


def even_kernel(n_taps: int, sigma_bins: float) -> np.ndarray:
    off = np.arange(n_taps) - (n_taps - 1) / 2.0
    k = np.exp(-0.5 * (off / sigma_bins) ** 2)
    return k / k.sum()


def kernel_for(dataset: str) -> np.ndarray:
    return even_kernel(**(RAT_KERNEL if dataset == "rich2014" else BAT_KERNEL))


# ----------------------------------------------------------------------------- data

def load_rat_raw():
    """Per session: animal, pyramidal cells, and per sub-epoch the stored occMap (bins x dir) and xcentre."""
    from scipy.io import loadmat
    from load_rich2014 import VALID_SESSIONS, pyramidal_mask, _scalar
    path = os.path.join(ROOT, "data", "data_science", "resSave.mat")
    store = loadmat(path, squeeze_me=False, struct_as_record=True)["resSave"][0]
    out = {}
    for idx in VALID_SESSIONS:
        rec = store[idx]
        animal = str(_scalar(rec["posMaze"][0, 0]["animal"]))
        valid = pyramidal_mask(rec["ID"])
        occ = {}
        for se in range(4):
            for c in np.flatnonzero(valid):
                inf = rec["rateMapInfoC"][c, se]
                if inf.size:
                    inf = inf[0, 0]
                    occ[se] = (np.asarray(inf["occMap"], float)[:, 0, :], np.asarray(inf["xcentre"], float).ravel())
                    break
        out[idx] = dict(animal=animal, rec=rec, valid=valid, occ=occ)
    return out, store


def load_data_maps(dataset: str) -> dict[int, RateMaps]:
    path = os.path.join(CACHE, f"data_maps_{dataset}.pkl")
    if os.path.isfile(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    if dataset == "rich2014":
        from load_rich2014 import load_all_sessions, maps_by_track_length
        tracks = {int(L): m for L, m in maps_by_track_length(load_all_sessions(download=False)).items()}
    else:
        tracks = {int(L): m for L, m in load_all_tunnels().items()}
    with open(path, "wb") as f:
        pickle.dump(tracks, f)
    return tracks


def load_processing() -> dict:
    with open(os.path.join(CACHE, "processing.pkl"), "rb") as f:
        return pickle.load(f)


# ----------------------------------------------------------------------------- network

def phi(x, act):
    return np.tanh(x) if act == "tanh" else erf(x)


def input_factor(x_pos: np.ndarray, R: float) -> np.ndarray:
    rho0 = np.exp(-0.5 * (np.abs(x_pos[:, None] - x_pos[None, :]) / R) ** 2)
    rho0[np.diag_indices(len(x_pos))] = np.maximum(np.diag(rho0), 1e-10)
    evals, evecs = np.linalg.eigh(rho0)
    return evecs * np.sqrt(np.clip(evals, 0.0, None))


def simulate_preacts(x_pos, R, gain, act, max_layer, rng, n_record=N_HIDDEN, factor=None, layers=None):
    """Preactivations (positions x n_record) of the recorded units, for each layer 1..max_layer (as in fig3 notebook)."""
    if factor is None:
        factor = input_factor(x_pos, R)
    u = factor @ rng.standard_normal((factor.shape[1], M_INPUT))
    w1 = gain * rng.standard_normal((N_HIDDEN, M_INPUT)) / np.sqrt(M_INPUT)
    x = u @ w1.T + rng.normal(0.0, SIGMA_B, size=N_HIDDEN)
    record = rng.choice(N_HIDDEN, size=n_record, replace=False) if n_record < N_HIDDEN else np.arange(N_HIDDEN)
    keep = set(layers) if layers is not None else set(range(1, max_layer + 1))
    out = {1: x[:, record].copy()} if 1 in keep else {}
    for layer in range(2, max_layer + 1):
        mask = rng.random((N_HIDDEN, N_HIDDEN)) < Q_CONN
        rows, cols = np.nonzero(mask)
        vals = gain * rng.standard_normal(rows.size) / np.sqrt(Q_CONN * N_HIDDEN)
        w = sp.csr_matrix((vals, (rows, cols)), shape=(N_HIDDEN, N_HIDDEN))
        x = np.asarray((w @ phi(x, act).T).T) + rng.normal(0.0, SIGMA_B, size=N_HIDDEN)
        if layer in keep:
            out[layer] = x[:, record].copy()
    return out


def soft_rate(pre, gain, eta):
    return np.logaddexp(0.0, BETA * (pre / gain - eta)) / BETA


# ----------------------------------------------------------------------------- recording pipeline

class TrackSetup:
    """Everything needed to 'record' model maps like the data maps of one track."""

    def __init__(self, dataset: str, L: int, data: RateMaps, proc: dict):
        self.dataset, self.L, self.data = dataset, int(L), data
        self.x = data.x
        valid_any = np.isfinite(data.rates).any(axis=0)
        self.sim_idx = np.flatnonzero(valid_any)
        self.x_sim = self.x[self.sim_idx]
        self.kernel = kernel_for(dataset)
        rates = data.rates
        self.data_mean = np.nanmean(rates, axis=1)
        self.data_peak = np.nanmax(rates, axis=1)
        self.nan_masks = ~np.isfinite(rates)
        if dataset == "rich2014":
            self.dwell = np.vstack([proc["rat_dwell"][(c.split("_")[0], self.L, int(d))]
                                    for c, d in zip(data.cell_id, data.direction)])
            self.passes = np.array([proc["rat_passes"][(c.split("_")[0], self.L, int(d))]
                                    for c, d in zip(data.cell_id, data.direction)])
            self.od_len_m = 0.2
        else:
            dw = proc["bat_dwell_per_map"][self.L]          # s per bin, uniform along the tunnel
            self.dwell = np.broadcast_to(dw[:, None], rates.shape).copy()
            self.passes = np.maximum(np.round(dw / (0.2 / 8.0)), 1).astype(int)   # flights at 8 m/s
            self.od_len_m = 1.5

    def scale_rates(self, r: np.ndarray, mode: str, rng) -> np.ndarray:
        """r: noise-free model maps (units x positions, arbitrary units) -> Hz."""
        m = r.mean(axis=1)
        if mode == "quantile":
            q = (np.argsort(np.argsort(m)) + 0.5) / len(m)
            target = np.quantile(self.data_mean, q)
            return r * (target / np.maximum(m, 1e-300))[:, None]
        if mode == "global":
            return r * (np.mean(self.data_mean) / np.mean(m))
        if mode == "peak":
            target = rng.choice(self.data_peak, size=len(m))
            return r * (target / np.maximum(r.max(axis=1), 1e-300))[:, None]
        raise ValueError(mode)

    def pass_gain(self, pick, cv, rng):
        """Mean over passes of a lognormal gain (CV = cv per pass, smooth over od_len_m): extra-Poisson variability."""
        from scipy.ndimage import gaussian_filter1d
        n_p = self.passes[pick]
        s2 = np.log(1.0 + cv ** 2)
        ell = self.od_len_m / float(np.median(np.diff(self.x)))
        acc = np.zeros((len(pick), self.data.n_bins))
        for p in range(int(n_p.max())):
            z = gaussian_filter1d(rng.standard_normal(acc.shape), ell, axis=1)
            z /= z.std(axis=1, keepdims=True)
            acc += np.where((n_p > p)[:, None], np.exp(np.sqrt(s2) * z - 0.5 * s2), 0.0)
        return acc / n_p[:, None]

    def record(self, r_sim: np.ndarray, rng, scale: str = "quantile", noise: bool = True,
               dwell_factor: float = 1.0, od_cv: float = 0.0) -> RateMaps:
        """Model maps on the simulated positions (units x len(sim_idx)) -> data-like RateMaps."""
        n = r_sim.shape[0]
        pick = rng.integers(0, self.data.n_maps, size=n)        # each unit borrows a data map's dwell and NaN mask
        hz = self.scale_rates(r_sim, scale, rng)
        full = np.zeros((n, self.data.n_bins))
        full[:, self.sim_idx] = hz
        if noise:
            dwell = self.dwell[pick] * dwell_factor
            dwell = np.where(np.isfinite(dwell), dwell, 0.0)
            if od_cv > 0:
                full = full * self.pass_gain(pick, od_cv, rng)
            counts = rng.poisson(full * dwell)
            sc = conv_rows(counts.astype(float), self.kernel)
            so = conv_rows(dwell, self.kernel)
            est = np.divide(sc, so, out=np.zeros_like(sc), where=so > 1e-12)
        else:
            est = conv_rows(full, self.kernel)
        est[self.nan_masks[pick]] = np.nan
        return RateMaps(length_m=float(self.data.length_m), path="model", x=self.x, rates=est,
                        cell_id=np.arange(n), direction=np.zeros(n, dtype=int))


def conv_rows(a: np.ndarray, k: np.ndarray) -> np.ndarray:
    from scipy.ndimage import convolve1d
    # even kernel: origin shift so the support matches conv(...,'same') in MATLAB
    return convolve1d(a, k[::-1], axis=1, mode="constant", cval=0.0, origin=-1 if len(k) % 2 == 0 else 0)


# ----------------------------------------------------------------------------- statistics

def field_stats_criteria(maps: RateMaps, min_peak_hz=1.0, min_field_peak_hz=1.0, min_bins=2,
                         min_width_m=0.0, r_th=FIELD_THRESHOLD) -> dict:
    """Like analysis.collect_field_stats, with standard inclusion criteria.

    Maps whose peak is below min_peak_hz are dropped (not counted as cells). A field (run of bins above
    r_th * map peak, as in analysis.map_fields) is kept if it spans >= min_bins bins and >= min_width_m,
    and its own peak is >= min_field_peak_hz. Coverage counts the bins of the kept fields.
    """
    x = maps.x
    dx = float(np.median(np.diff(x)))
    keep_maps, nf, cov, widths, gaps = [], [], [], [], []
    for i, row in enumerate(maps.rates):
        y = np.asarray(row, float)
        valid = np.isfinite(y)
        if not valid.any():
            continue
        peak = float(np.nanmax(y))
        if not np.isfinite(peak) or peak < min_peak_hz or peak <= 0:
            continue
        keep_maps.append(i)
        above = np.zeros(y.shape, bool)
        above[valid] = y[valid] > r_th * peak
        runs = field_runs(above)
        ok = [(a, b) for a, b in runs if (b - a) >= min_bins and (b - a) * dx >= min_width_m
              and np.nanmax(y[a:b]) >= min_field_peak_hz]
        runs = np.array(ok, dtype=int).reshape(-1, 2)
        nf.append(len(runs))
        inside = np.zeros(y.shape, bool)
        for a, b in runs:
            inside[a:b] = True
        cov.append(float(inside[valid].mean()))
        if len(runs):
            widths.extend((runs[:, 1] - runs[:, 0]) * dx)
        if len(runs) > 1:
            gaps.extend((runs[1:, 0] - runs[:-1, 1]) * dx)
    return dict(n_fields=np.array(nf, float), coverage=np.array(cov), widths=np.array(widths),
                gaps=np.array(gaps), keep=np.array(keep_maps, int))


def summarize(maps: RateMaps, criteria: bool = False) -> dict:
    """match_params.summarize_maps (identical definitions); with criteria, the field statistics are replaced."""
    st = summarize_maps(maps)
    if criteria:
        fs = field_stats_criteria(maps)
        sub = maps.rates[fs["keep"]] if fs["keep"].size >= 8 else maps.rates
        delta, rho = population_correlation_profile(sub, maps.x)
        st.update(n_fields=fs["n_fields"], widths=fs["widths"], gaps=fs["gaps"], coverage=fs["coverage"],
                  delta_m=delta, rho=rho, half_width_m=np.array([half_correlation_width(delta, rho)]))
        st["n_kept"] = np.array([fs["keep"].size])
    return st


def as_target(st: dict, maps: RateMaps) -> dict:
    """Data statistics in the format of match_params.build_targets."""
    return {"length_m": float(maps.length_m), "n_maps": int(maps.n_maps), "n_bins": int(maps.n_bins),
            "n_fields": st["n_fields"], "widths": st["widths"], "coverage": st["coverage"],
            "gaps": st["gaps"], "delta_m": st["delta_m"], "rho": st["rho"],
            "half_width_m": float(st["half_width_m"][0]),
            "rho_frac": rho_on_frac(st["delta_m"], st["rho"], maps.length_m)}


def score(st: dict, target: dict) -> dict:
    parts = score_against_length(st, target)
    parts["loss"] = combine_losses(parts)
    return parts


def brief(st: dict) -> dict:
    """Scalar summaries of one set of statistics."""
    nf, w, g, c = (np.asarray(st[k], float) for k in ("n_fields", "widths", "gaps", "coverage"))
    return dict(cov_mean=np.mean(c) if c.size else np.nan, nf_mean=np.mean(nf) if nf.size else np.nan,
                nf_sd=np.std(nf) if nf.size else np.nan, nf0=np.mean(nf == 0) if nf.size else np.nan,
                w_mean=np.mean(w) if w.size else np.nan, w_med=np.median(w) if w.size else np.nan,
                gap_mean=np.mean(g) if g.size else np.nan, gap_med=np.median(g) if g.size else np.nan,
                hw=float(np.asarray(st["half_width_m"]).ravel()[0]))

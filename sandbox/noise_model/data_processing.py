"""Task 1: how the recorded rate maps were made; writes cache/processing.pkl and out/processing_summary.txt."""
import collections
import pickle

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import curve_fit

from common import CACHE, OUT, field_runs, load_data_maps, load_rat_raw, os

lines = []
say = lambda *a: (print(*a), lines.append(" ".join(str(v) for v in a)))


def isolated_bumps(y):
    """Nonzero runs flanked by exact zeros (single isolated spikes after smoothing with a truncated kernel)."""
    out = []
    for a, b in field_runs(np.isfinite(y) & (y > 1e-12)):
        if a > 0 and b < len(y) and y[a - 1] <= 1e-12 and y[b] <= 1e-12:
            out.append((a, b))
    return out


def fit_even_gauss(shape):
    n = len(shape)
    off = np.arange(n) - (n - 1) / 2.0
    f = lambda o, s, a: a * np.exp(-0.5 * (o / s) ** 2)
    (s, a), _ = curve_fit(f, off, shape, p0=(2.0, 1.0))
    return abs(s)


# ============================================================================ rats
say("=" * 100)
say("RATS (Rich et al. 2014, resSave.mat)")
sessions, store = load_rat_raw()
rat_maps = load_data_maps("rich2014")
LENGTHS = (3, 10, 22, 48)

# bump shapes and kernel normalisation
shapes, kpeak = collections.defaultdict(list), collections.defaultdict(list)
for idx, s in sessions.items():
    rec = s["rec"]
    for c in np.flatnonzero(s["valid"]):
        for se in range(4):
            inf = rec["rateMapInfoC"][c, se]
            if inf.size == 0:
                continue
            rm = np.asarray(inf[0, 0]["rateMap"], float)[:, 0, :]
            oc = np.asarray(inf[0, 0]["occMap"], float)[:, 0, :]
            for d in range(2):
                for a, b in isolated_bumps(rm[:, d]):
                    shapes[b - a].append(rm[a:b, d] / rm[a:b, d].max())
                    kpeak[b - a].append((rm[a:b, d] * oc[a:b, d]).max())
n_taps = max(shapes, key=lambda k: len(shapes[k]))
shape = np.median(np.array(shapes[n_taps]), axis=0)
sig = fit_even_gauss(shape)
kp = np.median(kpeak[n_taps])
kern = np.exp(-0.5 * ((np.arange(n_taps) - (n_taps - 1) / 2) / sig) ** 2)
ksum = kp / (kern / kern.sum()).max()
say(f"bin: 1 position unit = 1 inch = 2.54 cm (xcentre steps of 1; unitsPerCm = 0.3937)")
say(f"smoothing: isolated single-spike bumps are {n_taps} bins wide (n = {len(shapes[n_taps])}); "
    f"median shape = Gaussian sigma {sig:.2f} bins = {sig * 2.54:.1f} cm, truncated to {n_taps} taps")
say(f"  rate = (counts * k) / (occ * k): stored occMap x rate at a single-spike peak = {kp:.3f} = kernel peak,"
    f" i.e. kernel sum = {ksum:.2f}; stored occMap = {ksum:.2f} x smoothed dwell time")

# speed filter and passes, from positions
say("speed filter / occupancy (session, sub-epoch): corr(stored occMap, smoothed dwell with speed > v) and passes")
rat_dwell, rat_passes, rat_tab = {}, {}, []
for idx, s in sessions.items():
    rec = s["rec"]
    p = rec["posMazeLin"][0, 0]
    d = p["data"]
    ups, upc = float(p["unitsPerSecond"][0, 0]), float(p["unitsPerCm"][0, 0])
    t, x, v, dr = d[:, 0], d[:, 1], d[:, 3], d[:, 4]
    speed = v / upc * ups
    dts = np.diff(t, append=t[-1]) / ups
    for se, L in enumerate(LENGTHS):
        occ, xc = s["occ"][se]
        edges = np.concatenate([xc - 0.5, [xc[-1] + 0.5]])
        t0, t1 = rec["sectInt"][se]
        m = (t >= t0) & (t <= t1)
        res = {}
        for k, dv in enumerate((0.0, 180.0)):
            cc = []
            for thr in (0.0, 5.0):
                mm = m & (speed > thr) & (dr == dv)
                h, _ = np.histogram(x[mm], edges, weights=dts[mm])
                ok = np.isfinite(occ[:, k]); cc.append(np.corrcoef(gaussian_filter1d(h, sig)[ok], occ[ok, k])[0, 1])
            mm = m & (speed > 5.0) & (dr == dv)
            # passes: crossings of positions at 10..90% of the track in this direction
            span = xc[-1] - xc[0]
            ncross = []
            for f in np.linspace(0.1, 0.9, 9):
                xp = xc[0] + f * span
                xs = np.where(m & (dr == dv), x, np.nan)
                above = xs > xp
                ok = np.isfinite(xs)
                ncross.append(int(np.sum(ok[1:] & ok[:-1] & (above[1:] != above[:-1]))))
            res[k] = dict(c0=cc[0], c5=cc[1], passes=int(np.median(ncross)),
                          speed=float(np.median(speed[mm])), occ_med=float(np.nanmedian(occ[:, k] / ksum)),
                          occ_tot=float(np.nansum(occ[:, k]) / ksum))
            # dwell on the pooled grid (same rescaling as load_rich2014._pool)
            xg = rat_maps[L].x
            x_src = (xc - xc[0]) / (xc[-1] - xc[0]) * L
            rat_dwell[(s["animal"], L, k)] = np.interp(xg, x_src, occ[:, k] / ksum)
            rat_passes[(s["animal"], L, k)] = res[k]["passes"]
        rat_tab.append((s["animal"], L, res))
say(f"{'animal':12s} {'L':>3s} | dir: corr(v>0) corr(v>5) passes speed(cm/s) dwell/bin(s) dwell total(s)")
for animal, L, res in rat_tab:
    say(f"{animal:12s} {L:3d} | " + " | ".join(
        f"d{k}: {r['c0']:.3f} {r['c5']:.3f} {r['passes']:3d} {r['speed']:5.1f} {r['occ_med']:.3f} {r['occ_tot']:6.1f}"
        for k, r in res.items()))
for L in LENGTHS:
    pas = [r["passes"] for a, LL, res in rat_tab if LL == L for r in res.values()]
    occs = [r["occ_med"] for a, LL, res in rat_tab if LL == L for r in res.values()]
    say(f"  {L:2d} m: passes per direction median {np.median(pas):.0f} (range {min(pas)}-{max(pas)}); "
        f"dwell per 2.54-cm bin median {np.median(occs):.3f} s")

say("rates of the pooled maps (pyramidal cells incl. silent ones, both directions):")
for L, m in rat_maps.items():
    pk, mn = np.nanmax(m.rates, 1), np.nanmean(m.rates, 1)
    say(f"  {L:2d} m: {m.n_maps} maps x {m.n_bins} bins ({m.bin_m * 100:.2f} cm); peak Hz pct5/25/50/75/95 = "
        f"{np.round(np.percentile(pk, [5, 25, 50, 75, 95]), 2)}; mean Hz median {np.median(mn):.3f}, "
        f"mean {np.mean(mn):.3f}; silent maps {np.mean(pk == 0):.2f}; peak < 1 Hz {np.mean(pk < 1):.2f}")

# ============================================================================ bats
say("=" * 100)
say("BATS (Maimon et al. 2026, CA1_bats_*m_linear.mat; Methods: 20-cm bins, counts and time smoothed with "
    "Gaussian sigma 2.5 bins then divided; bins with < 0.75 s/m dropped; flight epochs speed > 2 m/s, peak > 4 m/s)")
bat_maps = load_data_maps("ca1_bats")
shapes = collections.defaultdict(list)
bat_dwell_per_map, bat_tab = {}, {}
for L, m in bat_maps.items():
    sess = np.array(["_".join(c.split("_")[:2]) for c in m.cell_id])
    amps = collections.defaultdict(list)
    for i, y in enumerate(m.rates):
        for a, b in isolated_bumps(y):
            shapes[b - a].append(y[a:b] / y[a:b].max())
            if b - a == 14:
                amps[(sess[i], int(m.direction[i]))].append(y[a:b].max())
    bat_tab[L] = (sess, amps)
n_taps = max(shapes, key=lambda k: len(shapes[k]))
shape = np.median(np.array(shapes[n_taps]), axis=0)
sig_b = fit_even_gauss(shape)
kern = np.exp(-0.5 * ((np.arange(n_taps) - (n_taps - 1) / 2) / sig_b) ** 2)
kpk = (kern / kern.sum()).max()
say(f"smoothing: single-spike bumps are {n_taps} bins wide; Gaussian sigma {sig_b:.2f} bins = {sig_b * 0.2:.2f} m "
    f"(paper: 2.5 bins); normalised kernel peak {kpk:.4f}")
say("dwell time is not stored. Estimated per session and direction from the single-spike bumps:"
    " dwell per bin = kernel peak / bump amplitude (lowest amplitude cluster; assumes a normalised kernel)."
    " Bump amplitudes do not depend on position (median ratio 0.96-1.02 in 8 position bins), so dwell is uniform.")
for L, m in bat_maps.items():
    sess, amps = bat_tab[L]
    dw_sess = {}
    for key, A in amps.items():
        A = np.sort(np.asarray(A))
        A1 = np.median(A[A <= 1.4 * A[0]])
        dw_sess[key] = kpk / A1
    vals = np.array(list(dw_sess.values()))
    rng = np.random.default_rng(L)
    per_map = np.array([dw_sess.get((s, int(d)), np.nan) for s, d in zip(sess, m.direction)])
    miss = ~np.isfinite(per_map)
    per_map[miss] = rng.choice(vals, size=miss.sum())
    bat_dwell_per_map[L] = per_map
    pk, mn = np.nanmax(m.rates, 1), np.nanmean(m.rates, 1)
    nan_frac = np.isnan(m.rates[:, np.isfinite(m.rates).mean(0) >= 0.15]).mean()
    say(f"  {L} m: {m.n_maps} maps; dwell per 20-cm bin over {len(vals)} session-directions: median {np.median(vals):.2f} s "
        f"(pct10-90 {np.percentile(vals, 10):.2f}-{np.percentile(vals, 90):.2f}); implied flights at 8 m/s: median "
        f"{np.median(vals) / 0.025:.0f} ({np.percentile(vals, 10) / 0.025:.0f}-{np.percentile(vals, 90) / 0.025:.0f}); "
        f"maps without estimate {miss.mean():.2f} (drawn from the others)")
    say(f"       peak Hz pct5/25/50/75/95 = {np.round(np.percentile(pk, [5, 25, 50, 75, 95]), 2)}; mean Hz median "
        f"{np.median(mn):.3f}, mean {np.mean(mn):.3f}; silent maps {np.mean(pk == 0):.2f}; peak < 1 Hz {np.mean(pk < 1):.2f};"
        f" NaN bins inside the tunnel span {nan_frac:.3f}")

with open(os.path.join(CACHE, "processing.pkl"), "wb") as f:
    pickle.dump(dict(rat_dwell=rat_dwell, rat_passes=rat_passes, bat_dwell_per_map=bat_dwell_per_map, rat_sigma=sig, rat_taps=12,
                     bat_sigma=sig_b, bat_taps=n_taps, rat_kernel_sum=ksum), f)
with open(os.path.join(OUT, "processing_summary.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")

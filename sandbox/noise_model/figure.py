"""Task 5: data vs noise-free vs noise-matched model on the longest track of each dataset -> out/noise_model_diagnostic.png

    python figure.py --tag selected
"""
import argparse
import pickle

from common import CACHE, LABEL, LONGEST, OUT, load_data_maps, np, os
from match_params import mean_stats

import paper_style as ps
from paper_style import plt

COL = {"data": ps.DATA_COLOR, "paper160": ps.MODEL_CMAP(0.4), "noisy": ps.MODEL_CMAP(0.85)}
NAME = {"data": "Data", "paper160": "Model, noise-free (paper)", "noisy": "Model, noise-matched"}


def hist(ax, vals, bins, key):
    for k in ("data", "paper160", "noisy"):
        v = np.asarray(vals[k], float)
        v = v[np.isfinite(v)]
        h, _ = np.histogram(np.clip(v, bins[0], bins[-1] - 1e-9), bins)
        h = h / max(h.sum(), 1)
        if k == "data":
            ax.bar(0.5 * (bins[:-1] + bins[1:]), h, width=np.diff(bins), color=COL[k], alpha=0.35, lw=0)
        ax.step(bins, np.r_[h, h[-1]], where="post", color=COL[k], lw=1.3 if k != "data" else 1.0,
                ls="-" if k != "paper160" else (0, (3, 1.5)))
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="selected")
    args = ap.parse_args()
    ps.apply()
    with open(os.path.join(OUT, f"eval_{args.tag}.pkl"), "rb") as f:
        ev = pickle.load(f)
    with open(os.path.join(CACHE, "data_targets.pkl"), "rb") as f:
        targets = pickle.load(f)
    fig, axes = plt.subplots(2, 6, figsize=(11.0, 4.4), gridspec_kw=dict(width_ratios=[1.6, 1, 1, 1, 1, 1.1]))
    for row, ds in enumerate(("ca1_bats", "rich2014")):
        L = LONGEST[ds]
        res = [o for p, o in ev["results"] if p["dataset"] == ds and p["name"] == "selected" and p["L"] == L]
        st = {"data": targets[ds][L]["all"], "paper160": mean_stats([o["paper160"] for o in res]),
              "noisy": mean_stats([o["noisy"] for o in res])}
        ax = axes[row, 0]                                   # example maps: same units, noise-free vs recorded
        ex = next(o["examples"] for o in res if "examples" in o)
        x = ex["x"]
        nf = np.array([np.nansum(np.diff(np.r_[0, (r > 0.2 * np.nanmax(r)).astype(int)]) == 1) if np.nanmax(r) > 0 else 0
                       for r in ex["clean"]])
        pk = np.nanmax(ex["clean"], 1)
        mid = np.argsort(pk)[len(pk) // 3: 2 * len(pk) // 3]          # middle third of peak rates
        pick = [i for i in mid if nf[i] >= 2][:3]
        for k, i in enumerate(pick):
            off = 1.25 * (2 - k)
            for key, c, lw in (("clean", COL["paper160"], 2.0), ("noisy", COL["noisy"], 0.7)):
                y = ex[key][i]
                ax.plot(x, y / np.nanmax(ex["clean"][i]) + off, color=c, lw=lw)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("Position (m)")
        ax.set_title(f"{LABEL[ds]}, {L} m: model units\n(light: noise-free, dark: recorded)", fontsize=6.5)
        bm = load_data_maps(ds)[L].bin_m
        specs = [
            ("coverage", "Coverage", np.linspace(0, 0.4 if ds == "ca1_bats" else 0.2, 21)),
            ("n_fields", "# Fields", np.arange(-0.5, 25.5 if ds == "ca1_bats" else 20.5, 1.0)),
            ("widths", "Field width (m)", np.arange(0, (12 if ds == "ca1_bats" else 1.6) + 1e-9,
                                                    0.4 if ds == "ca1_bats" else 0.08)),
            ("gaps", "Gap width (m)", np.linspace(0, 60 if ds == "ca1_bats" else 20, 31)),
        ]
        for j, (key, lab, bins) in enumerate(specs, start=1):
            ax = axes[row, j]
            hist(ax, {k: st[k][key] for k in st}, bins, key)
            ax.set_xlabel(lab)
            for t, k in enumerate(("data", "paper160", "noisy")):
                ax.text(0.98, 0.97 - 0.11 * t, f"{np.mean(st[k][key]):.2f}±{np.std(st[k][key]):.2f}",
                        transform=ax.transAxes, ha="right", va="top", fontsize=6, color=COL[k])
        ax = axes[row, 5]
        for k in ("data", "paper160", "noisy"):
            d, r = np.asarray(st[k]["delta_m"]), np.asarray(st[k]["rho"])
            ax.plot(d, r / r[0], color=COL[k], lw=1.2, ls="-" if k != "paper160" else (0, (3, 1.5)))
            hw = float(np.ravel(st[k]["half_width_m"])[0])
            ax.text(0.98, 0.97 - 0.11 * ["data", "paper160", "noisy"].index(k), f"hw {hw:.2f} m",
                    transform=ax.transAxes, ha="right", va="top", fontsize=6, color=COL[k])
        ax.set_xlim(0, 0.25 * L)
        ax.set_xlabel(r"$\Delta x$ (m)")
        ax.set_ylabel(r"$\rho(\Delta x)/\rho(0)$")
    handles = [plt.Line2D([], [], color=COL[k], lw=1.4, ls="-" if k != "paper160" else (0, (3, 1.5))) for k in COL]
    fig.legend(handles, [NAME[k] for k in COL], loc="upper center", ncol=3, frameon=False, fontsize=7)
    fig.text(0.01, 0.005, "Model: selected configurations (bats erf D8 g8 eta1.5 R240 m; rats tanh D10 g2 eta1.5 R1.5 m), "
             "8 networks x 2000 units.\nNoise-matched = rates scaled to the data's mean-rate quantiles, Poisson counts "
             "with the data's dwell time, data bins + smoothing + NaN masks. Numbers: mean ± s.d. over cells / fields.",
             fontsize=5.5, color="0.35")
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    path = os.path.join(OUT, "noise_model_diagnostic.png")
    fig.savefig(path, dpi=200)
    print("wrote", path)


if __name__ == "__main__":
    main()

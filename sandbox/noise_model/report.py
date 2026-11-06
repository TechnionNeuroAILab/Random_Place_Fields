"""Summary table of evaluate.py (out/eval_<tag>.pkl) and refit.py (out/refit_*.csv) -> out/summary_<tag>.txt.

    python report.py --tag selected
"""
import argparse
import csv
import pickle

from common import CACHE, LABEL, OUT, brief, np, os, score
from match_params import mean_stats

NAMES = {
    "paper160": "noise-free, 160 bins (paper)",
    "clean": "noise-free, data bins+smoothing+mask, rates->Hz",
    "noisy": "noise-matched (Poisson, mean-rate quantiles)",
    "noisy_global": "noise-matched, one global rate gain",
    "noisy_peak": "noise-matched, random peak rates",
    "noisy_dwell0.5": "noise-matched, dwell x0.5",
    "noisy_dwell2": "noise-matched, dwell x2",
    "noisy_od": "noise-matched + lap gain CV=1 (overdispersed)",
    "noisy_od_crit": "CRITERIA noise-matched + lap gain CV=1",
    "clean_crit": "CRITERIA noise-free (data bins)",
    "noisy_crit": "CRITERIA noise-matched",
    "noisy_peak_crit": "CRITERIA noise-matched, random peaks",
}
COLS = [("cov_mean", "cov", 3), ("nf_mean", "nf", 2), ("nf_sd", "nf_sd", 2), ("nf0", "nf=0", 2),
        ("w_mean", "width", 2), ("w_med", "w_med", 2), ("gap_mean", "gap", 1), ("gap_med", "gap_med", 1),
        ("hw", "hw", 2)]
LCOLS = [("loss", "LOSS", 3), ("loss_nfields", "nf_term", 3), ("loss_width", "w_term", 4), ("loss_hw", "hw_term", 3),
         ("loss_rho", "rho_term", 4), ("loss_coverage", "cov_term", 3)]


def fmt(vals, nd):
    v = np.asarray(vals, float)
    if v.size == 1:
        return f"{v[0]:.{nd}f}"
    return f"{np.nanmean(v):.{nd}f}±{np.nanstd(v):.{nd}f}"


def table(ev, lines):
    say = lambda s="": (print(s), lines.append(s))
    with open(os.path.join(CACHE, "data_targets.pkl"), "rb") as f:
        targets = pickle.load(f)
    variants = ev["variants"]
    for ds, name, cfg in ev["configs"]:
        res = [(p, o) for p, o in ev["results"] if p["dataset"] == ds and p["name"] == name]
        Ls = sorted({p["L"] for p, _ in res})
        say("=" * 150)
        say(f"{LABEL[ds]} -- {name}: {cfg} -- {len(res) // len(Ls)} networks x 2000 units per track; "
            "model columns: mean±s.d. across networks")
        head = f"{'':48s}" + "".join(f"{c[1]:>15s}" for c in COLS)
        for L in Ls:
            say(f"--- {L} m")
            say(head + "".join(f"{c[1]:>15s}" for c in LCOLS[:3]))
            for crit in ("all", "crit"):
                t = targets[ds][L][crit]
                b = brief(dict(t, half_width_m=[t["half_width_m"]]))
                say(f"{'DATA' + (' (criteria)' if crit == 'crit' else ''):48s}" + "".join(f"{fmt([b[c[0]]], c[2]):>15s}" for c in COLS))
            for v in variants:
                outs = [o[v] for p, o in res if p["L"] == L]
                bs = [brief(o) for o in outs]
                sc = [o["score"] for o in outs]
                say(f"{NAMES[v]:48s}" + "".join(f"{fmt([b[c[0]] for b in bs], c[2]):>15s}" for c in COLS)
                    + "".join(f"{fmt([s[c[0]] for s in sc], c[2]):>15s}" for c in LCOLS[:3]))
        say(f"--- loss averaged over track lengths (per network: mean±s.d.; pooled: all networks pooled, as in the paper)")
        say(f"{'':48s}" + "".join(f"{c[1]:>15s}" for c in LCOLS) + f"{'pooled LOSS':>13s}")
        for v in variants:
            seeds = sorted({(p["seed"] % 1000) // 100 for p, _ in res})
            per = {c[0]: [] for c in LCOLS}
            for s in seeds:
                sc = [o[v]["score"] for p, o in res if (p["seed"] % 1000) // 100 == s]
                for c in LCOLS:
                    per[c[0]].append(np.nanmean([x[c[0]] for x in sc]))
            pooled = []
            for L in Ls:
                st = mean_stats([o[v] for p, o in res if p["L"] == L])
                pooled.append(score(st, targets[ds][L]["crit" if v.endswith("crit") else "all"])["loss"])
            say(f"{NAMES[v]:48s}" + "".join(f"{fmt(per[c[0]], c[2]):>15s}" for c in LCOLS) + f"{np.mean(pooled):13.3f}")


def refit_table(lines):
    say = lambda s="": (print(s), lines.append(s))
    for ds in ("rich2014", "ca1_bats"):
        path = os.path.join(OUT, f"refit_{ds}.csv")
        if not os.path.isfile(path):
            continue
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        say("=" * 150)
        say(f"{LABEL[ds]} -- tanh re-fit (3 networks x 500 units per track, same networks for all pipelines)")
        longest = max(int(k.split("_")[-1][:-1]) for k in rows[0] if k.startswith("loss_") and k.endswith("m"))
        for pipe in ("clean", "noisy", "noisy_crit"):
            rr = sorted([r for r in rows if r["pipeline"] == pipe], key=lambda r: float(r["loss"]))
            say(f"--- pipeline {pipe}: 5 best (gain, R, D, eta)")
            for r in rr[:5]:
                say(f"  g={float(r['gain']):g} R={float(r['R']):g} D={r['layer']} eta={float(r['eta']):g}  loss {float(r['loss']):.3f}"
                    f"  [nf {float(r['loss_nfields']):.3f} w {float(r['loss_width']):.4f} hw {float(r['loss_hw']):.3f} "
                    f"rho {float(r['loss_rho']):.4f} cov {float(r['loss_coverage']):.3f}]  at {longest} m: nf {float(r[f'nf_mean_{longest}m']):.2f}"
                    f"±{float(r[f'nf_sd_{longest}m']):.2f}, width {float(r[f'w_mean_{longest}m']):.2f} m")
        sel = {"rich2014": (2.0, 1.5, 10, 1.5), "ca1_bats": (8.0, 240.0, 8, 1.5)}[ds]
        for pipe in ("clean", "noisy", "noisy_crit"):
            rr = sorted([r for r in rows if r["pipeline"] == pipe], key=lambda r: float(r["loss"]))
            for rank, r in enumerate(rr):
                if (float(r["gain"]), float(r["R"]), int(r["layer"]), float(r["eta"])) == sel:
                    say(f"  tanh g={sel[0]:g} R={sel[1]:g} D={sel[2]} eta={sel[3]:g} under {pipe}: rank {rank + 1}/{len(rr)}, loss {float(r['loss']):.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", default=["selected"])
    args = ap.parse_args()
    lines = []
    with open(os.path.join(OUT, "processing_summary.txt")) as f:
        lines += ["DATA PROCESSING (data_processing.py)", f.read()]
    for tag in args.tags:
        path = os.path.join(OUT, f"eval_{tag}.pkl")
        if os.path.isfile(path):
            with open(path, "rb") as f:
                table(pickle.load(f), lines)
    refit_table(lines)
    with open(os.path.join(OUT, "summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

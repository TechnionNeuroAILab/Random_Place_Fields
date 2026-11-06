if RECOMPUTE_SCAN:
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    proc = subprocess.run([sys.executable, "../ca1_analysis/network_scan.py", "--dataset", "both", "--n-jobs", "16"],
                          env=env, capture_output=True, text=True)
    print(proc.stdout[-3000:], proc.stderr[-2000:])
    proc.check_returncode()


def read_scores(ds, scan="tanh"):
    # Scored configurations of one scan, numbers converted, sorted from best to worst.
    rows = []
    with open(os.path.join(SCORES_DIR, f"{ds}_scores_{scan}.csv"), newline="") as f:
        for r in csv.DictReader(f):
            for k in r:
                if k.startswith("loss") or k in ("gain", "eta", "scale"):
                    r[k] = float(r[k])
            r["layer"] = int(float(r["layer"]))
            if np.isfinite(r["loss"]):
                rows.append(r)
    return sorted(rows, key=lambda r: r["loss"])


def key(r):
    # Identifies a configuration.
    return (r["activation"], int(r["layer"]), float(r["gain"]), float(r["eta"]), r["scale_mode"],
            round(float(r["scale"]), 9))


def describe(r):
    # Short description of a configuration.
    inp = f"R={float(r['scale']):g} m" if r["scale_mode"] == "rbf" else f"arc {float(r['scale']) / np.pi:.2f}pi"
    return (f"{r['activation']:8s} D={int(r['layer']):<2d}  g={float(r['gain']):<2g}  "
            f"eta={float(r['eta']):<4g} {inp:12s}")


scores = {ds: read_scores(ds) for ds in DATASETS}
for ds, label in DATASETS.items():
    print(f"{label}: 5 best of {len(scores[ds])} configurations")
    for i, r in enumerate(scores[ds][:5], start=1):
        print(f"  {i:2d}. {r['loss']:.3f}   {describe(r)}")

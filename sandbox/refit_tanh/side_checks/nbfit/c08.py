best = {ds: min([x for x in reevaluated if x["dataset"] == ds], key=lambda x: x["loss"]) for ds in DATASETS}
CHOSEN = {ds: best[ds]["row"] for ds in DATASETS}    # copied into fig3_data_vs_model.ipynb

for ds, label in DATASETS.items():
    scan_rank = {key(r): i for i, r in enumerate(scores[ds], start=1)}
    rows = sorted([x for x in reevaluated if x["dataset"] == ds], key=lambda x: x["loss"])
    print(f"{label}: re-evaluated loss (mean +- s.e.m. over 4 sets of 8 networks), scan loss (scan rank), configuration")
    for x in rows[:5]:
        r = x["row"]
        mark = "  (chosen)" if key(r) == key(CHOSEN[ds]) else ""
        print(f"  {x['loss']:.3f} +- {x['sem']:.3f}  {r['loss']:.3f} ({scan_rank[key(r)]:2d})  {describe(r)}{mark}")
    print("  terms of the chosen one: " + "  ".join(f"{k[5:]} {v:.3f}" for k, v in best[ds]["terms"].items()))

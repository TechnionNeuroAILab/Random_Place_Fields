import sys
import pandas as pd
scan = sys.argv[1] if len(sys.argv) > 1 else "tanh"
D = "/tmp/claude-1003/-home-stefano-projects-RandomPlaceFields-Rich/8e15b63b-b3da-4e25-9452-70526fa1f78f/scratchpad"
for ds in ("rich2014", "ca1_bats"):
    df = pd.read_csv(f"{D}/{ds}_scores_{scan}.csv")
    df = df[pd.to_numeric(df.loss, errors="coerce").notna()].sort_values("loss")
    print(f"\n== {ds}: {len(df)} configs")
    print(df[["loss", "layer", "gain", "eta", "scale", "loss_rho", "loss_hw", "loss_nfields", "loss_width", "loss_coverage"]].head(12).to_string(index=False))
    for p in ("layer", "gain", "eta", "scale"):
        prof = df.groupby(p).loss.min()
        top20 = df.head(20)[p].value_counts().sort_index()
        print(f"  {p}: min loss " + "  ".join(f"{k:g}:{v:.3f}" for k, v in prof.items()))
        print(f"       top20 counts " + "  ".join(f"{k:g}:{v}" for k, v in top20.items()))

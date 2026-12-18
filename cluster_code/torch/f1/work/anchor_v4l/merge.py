import sys, pandas as pd
base, anc, out = sys.argv[1:4]
b = pd.read_csv(base).set_index("clip_id")
a = pd.read_csv(anc).set_index("clip_id")
ov = pd.read_csv("preds/end_stack/overlap_detect.csv").set_index("clip_id").score
a = a[ov.reindex(a.index).fillna(0) < 0.995]
cols = ["fraction_start", "fraction_end"] + [f"{p}{i}" for i in range(1, 7) for p in "xy"]
assert a.index.isin(b.index).all()
n0 = len(b)
b.loc[a.index, cols] = a[cols].to_numpy()
assert len(b) == n0
b.reset_index().to_csv(out, index=False, float_format="%.7f")
print(f"replaced {len(a)} rows of {n0} -> {out}")

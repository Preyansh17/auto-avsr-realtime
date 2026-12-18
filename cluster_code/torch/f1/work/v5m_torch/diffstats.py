import pandas as pd, numpy as np, sys
M = "/scratch/pa2753/f1/repo_b/output/a1_mlpe/"
a = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "sub_v5m_torch.csv").set_index("clip_id")
b = pd.read_csv(M + "v5m_sub_v5m.csv").set_index("clip_id").loc[a.index]
assert list(a.columns) == list(b.columns) and (a.track == b.track).all()
seen = a.track.isin(pd.read_csv("/scratch/pa2753/f1/data/train.csv").track.unique())
v = [c for c in a.columns if c != "track"]
d = (a[v] - b[v]).abs(); ch = d.max(axis=1) > 0
pt = np.stack([np.sqrt((a[f"x{k}"] - b[f"x{k}"]) ** 2 + (a[f"y{k}"] - b[f"y{k}"]) ** 2) for k in range(1, 7)], 1)
pm, pa = pt.max(1)[ch.values], pt.mean(1)[ch.values]
print("changed rows", int(ch.sum()), "of", len(a), "| unseen changed", int((ch & ~seen).sum()), "| seen changed", int((ch & seen).sum()), "of", int(seen.sum()))
print("max path-point shift (m) over changed rows: median %.3f p90 %.3f max %.3f" % (np.median(pm), np.percentile(pm, 90), pm.max()))
print("mean-of-6-points shift (m): median %.3f p90 %.3f max %.3f" % (np.median(pa), np.percentile(pa, 90), pa.max()))
f = d[["fraction_start", "fraction_end"]].max(axis=1)
print("start/end fraction |d| on changed rows: median %.2e p90 %.2e max %.2e; rows >1e-4: %d" % (f[ch].median(), f[ch].quantile(.9), f.max(), int((f > 1e-4).sum())))
print("changed rows by track:", a.track[ch].value_counts().to_dict())

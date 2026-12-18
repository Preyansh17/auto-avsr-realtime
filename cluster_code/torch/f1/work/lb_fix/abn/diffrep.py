import sys, numpy as np, pandas as pd
sys.path.insert(0, "/scratch/pa2753/f1/repo/src")
from submission import track_csv
R = "/scratch/pa2753/f1"
a_path, b_path = sys.argv[1:3]   # a = reference (v4m), b = candidate/control
A = pd.read_csv(a_path).set_index("clip_id"); B = pd.read_csv(b_path).set_index("clip_id").reindex(A.index)
lab = pd.read_csv(f"{R}/work/audio_adapt/labels.csv").set_index("clip_id")
ov = pd.read_csv(f"{R}/preds/end_stack/overlap_detect.csv").set_index("clip_id").score
tr = set(pd.read_csv(f"{R}/data/train.csv").track)
grp = pd.Series("unseen", index=A.index)
seen = A.track.isin(tr)
grp[seen & (ov.reindex(A.index).fillna(0) >= 0.995)] = "exact638"
s2 = seen & (grp != "exact638")
grp[s2 & (lab.only.reindex(A.index) == 1)] = "seen_only1"
grp[s2 & (lab.only.reindex(A.index) == 0)] = "seen_only0"
L = {}
for t in A.track.unique():
    m = pd.read_csv(track_csv(f"{R}/data", t)).sort_values("fraction")
    xy = m[["x_m","y_m"]].to_numpy(); xy = np.r_[xy, xy[:1]]
    L[t] = np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()
Lm = A.track.map(L).to_numpy()
P = [f"{p}{k}" for k in range(1, 7) for p in "xy"]
dstart = np.abs(B.fraction_start - A.fraction_start).to_numpy() * Lm
dspan = np.abs((B.fraction_end - B.fraction_start) - (A.fraction_end - A.fraction_start)).to_numpy() * Lm
dpts = np.stack([np.hypot(B[f"x{k}"] - A[f"x{k}"], B[f"y{k}"] - A[f"y{k}"]).to_numpy() for k in range(1, 7)], 1)
dpt = dpts.mean(1); dptmax = dpts.max(1)
chg = (np.abs(B[["fraction_start","fraction_end"]+P].to_numpy() - A[["fraction_start","fraction_end"]+P].to_numpy()) > 1e-6).any(1)
print("max abs diff over all values: %.3g" % np.abs(B[["fraction_start","fraction_end"]+P].to_numpy() - A[["fraction_start","fraction_end"]+P].to_numpy()).max())
print("track col identical:", (A.track == B.track).all(), "| rows", len(A))
print("%-11s %6s %7s | %-17s | %-17s | %-17s" % ("group","rows","changed","start m med/p90","span m med/p90","path-pt m med/p90"))
for g in ["seen_only1","seen_only0","exact638","unseen","ALL"]:
    m = (grp == g).to_numpy() if g != "ALL" else np.ones(len(A), bool)
    c = m & chg
    f = lambda v: "%.2f / %.2f" % (np.median(v[m]), np.percentile(v[m], 90)) if m.any() else "-"
    print("%-11s %6d %7d | %-17s | %-17s | %-17s" % (g, m.sum(), c.sum(), f(dstart), f(dspan), f(dpt)))
m = (grp == "seen_only1").to_numpy()
spA = ((A.fraction_end - A.fraction_start).to_numpy() * Lm); spB = ((B.fraction_end - B.fraction_start).to_numpy() * Lm)
print("only==1 mean span ratio cand/ref: %.4f (median %.4f); mean span ref %.1f m cand %.1f m" % ((spB[m]/spA[m]).mean(), np.median(spB[m]/spA[m]), spA[m].mean(), spB[m].mean()))
print("only==1 signed start shift mean %.2f m, signed span shift mean %.2f m" % (((B.fraction_start - A.fraction_start).to_numpy()*Lm)[m].mean(), (spB-spA)[m].mean()))
print("changed rows outside only==1:", (chg & ~m).sum(), "by group:", pd.Series(grp[chg & ~m].values).value_counts().to_dict())

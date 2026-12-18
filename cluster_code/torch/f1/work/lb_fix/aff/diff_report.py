import sys
import numpy as np, pandas as pd
sys.path.insert(0, "/scratch/pa2753/f1/repo/src")
from speed_from_map import resample
R = "/scratch/pa2753/f1"
cand = pd.read_csv(sys.argv[1]).set_index("clip_id")
ref = pd.read_csv(f"{R}/preds/sub/sub_v4m_anchor.csv").set_index("clip_id")
assert (cand.index == ref.index).all() and (cand.track == ref.track).all()
lab = pd.read_csv(f"{R}/work/audio_adapt/labels.csv").set_index("clip_id")
ov = pd.read_csv(f"{R}/preds/end_stack/overlap_detect.csv").set_index("clip_id")
ex = set(ov.index[ov.score >= 0.995])
grp = pd.Series("unseen", index=ref.index)
seen = ref.index.isin(lab.index)
grp[seen & (lab["only"].reindex(ref.index).fillna(-1) == 0).to_numpy()] = "only0_seen"
grp[seen & (lab["only"].reindex(ref.index).fillna(-1) == 1).to_numpy()] = "only1_seen"
grp[ref.index.isin(ex)] = "exact638"
print(grp.value_counts().to_dict())
L = {t: resample(f"{R}/data", t)[1] for t in ref.track.unique() if t in set(lab.track)}
Lm = ref.track.map(L).to_numpy(dtype=float)
fs0, fe0, fs1, fe1 = [d[c].to_numpy() for d in (ref, cand) for c in ("fraction_start", "fraction_end")]
dstart = (((fs1 - fs0) + 0.5) % 1 - 0.5) * Lm
sp0 = ((fe0 - fs0) % 1) * Lm; sp1 = ((fe1 - fs1) % 1) * Lm
dspan = sp1 - sp0
P = np.stack([ref[[f"x{i}", f"y{i}"]].to_numpy() for i in range(1, 7)], 1)
Q = np.stack([cand[[f"x{i}", f"y{i}"]].to_numpy() for i in range(1, 7)], 1)
dp = np.linalg.norm(Q - P, axis=2)  # n x 6
tol = 1e-5
vcols = ["fraction_start", "fraction_end"] + [f"{a}{k}" for k in range(1, 7) for a in "xy"]
chg = (np.abs(cand[vcols].to_numpy() - ref[vcols].to_numpy()) > tol).any(1)
print(f"{'group':12s} {'n':>5s} {'changed':>7s} | start med/p90 | span med/p90 | path med/p90 (all pts) | span ratio mean (cand/v4m)")
for g in ["only1_seen", "only0_seen", "exact638", "unseen"]:
    m = (grp == g).to_numpy()
    f = lambda a: f"{np.median(np.abs(a[m])):7.2f}/{np.percentile(np.abs(a[m]), 90):7.2f}"
    ratio = (sp1[m] / np.maximum(sp0[m], 1e-9)).mean() if m.any() else float("nan")
    print(f"{g:12s} {m.sum():5d} {chg[m].sum():7d} | {f(dstart)} | {f(dspan)} | {f(dp.ravel().reshape(-1, 6).max(1) * 0 + dp.mean(1))} (per-row mean) | ratio {ratio:.4f}")
    mm = m & chg
    if mm.any():
        print(f"{'':12s} changed rows only: start {np.median(np.abs(dstart[mm])):.2f}/{np.percentile(np.abs(dstart[mm]),90):.2f}  span {np.median(np.abs(dspan[mm])):.2f}/{np.percentile(np.abs(dspan[mm]),90):.2f}  path(all pts) {np.median(dp[mm]):.2f}/{np.percentile(dp[mm],90):.2f}  max |dstart| {np.abs(dstart[mm]).max():.1f} max |dpath| {dp[mm].max():.1f}")
    if g == "only1_seen":
        print(f"{'':12s} signed: mean dspan {dspan[m].mean():+.2f} m, median {np.median(dspan[m]):+.2f}; mean dstart {dstart[m].mean():+.2f} median {np.median(dstart[m]):+.2f}; median span ratio {np.median(sp1[m]/sp0[m]):.4f}")
print("total changed rows:", int(chg.sum()))
print("rows with end<start:", int((fe1 < fs1).sum()), "(v4m:", int((fe0 < fs0).sum()), ")")

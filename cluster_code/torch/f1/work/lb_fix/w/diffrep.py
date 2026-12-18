import sys, numpy as np, pandas as pd
cand, ref = sys.argv[1:3]
R = "/scratch/pa2753/f1/"
c = pd.read_csv(cand).set_index("clip_id"); v = pd.read_csv(ref).set_index("clip_id")
assert (c.index == v.index).all() and (c.track == v.track).all()
lab = pd.read_csv(R + "work/audio_adapt/labels.csv").set_index("clip_id")
ov = pd.read_csv(R + "preds/end_stack/overlap_detect.csv").set_index("clip_id").score
seen = set(pd.read_csv(R + "data/train.csv").track)
L = {}
for t in c.track.unique():
    import os
    if not os.path.exists(f"{R}data/tracks/{t}.csv"): L[t] = 1.0; continue
    m = pd.read_csv(f"{R}data/tracks/{t}.csv"); xy = m[["x_m", "y_m"]].to_numpy()
    L[t] = float(np.linalg.norm(np.diff(np.r_[xy, xy[:1]], axis=0), axis=1).sum())
Lm = c.track.map(L).to_numpy()
ex = (ov.reindex(c.index).fillna(0) >= 0.995).to_numpy()
un = (~c.track.isin(seen)).to_numpy()
on = (lab["only"].reindex(c.index).fillna(0) == 1).to_numpy()
groups = {"only==1 seen": on & ~ex & ~un, "only==0 seen (not exact)": ~on & ~ex & ~un, "exact-638": ex, "unseen": un}
print("group sizes:", {k: int(g.sum()) for k, g in groups.items()}, "| only==1 & exact:", int((on & ex).sum()), "| only==1 & unseen:", int((on & un).sum()))
cols = [c_ for c_ in c.columns if c_ != "track"]
dfs = ((c.fraction_start - v.fraction_start + 0.5) % 1 - 0.5).abs().to_numpy() * Lm
spc = ((c.fraction_end - c.fraction_start) % 1); spv = ((v.fraction_end - v.fraction_start) % 1)
dsp = (spc - spv).abs().to_numpy() * Lm
dp = np.stack([np.hypot(c[f"x{k}"] - v[f"x{k}"], c[f"y{k}"] - v[f"y{k}"]) for k in range(1, 7)], 1)
chg = (np.abs(c[cols].to_numpy() - v[cols].to_numpy()) > 5e-7).any(1)
print(f"{'group':26s} {'n':>5s} {'changed':>7s} | start med/p90 | span med/p90 | path pts med/p90 (m, over changed rows)")
for k, g in groups.items():
    gc = g & chg
    if gc.sum() == 0:
        print(f"{k:26s} {g.sum():5d} {0:7d} |"); continue
    print(f"{k:26s} {g.sum():5d} {gc.sum():7d} | {np.median(dfs[gc]):6.2f} {np.percentile(dfs[gc],90):6.2f} | {np.median(dsp[gc]):6.2f} {np.percentile(dsp[gc],90):6.2f} | {np.median(dp[gc]):6.2f} {np.percentile(dp[gc],90):6.2f}")
    gg = g
    print(f"{'  (all rows in group)':26s} {'':5s} {'':7s} | {np.median(dfs[gg]):6.2f} {np.percentile(dfs[gg],90):6.2f} | {np.median(dsp[gg]):6.2f} {np.percentile(dsp[gg],90):6.2f} | {np.median(dp[gg]):6.2f} {np.percentile(dp[gg],90):6.2f}")
g = groups["only==1 seen"]
print("mean span ratio cand/v4m on only==1 seen:", float((spc.to_numpy()[g] / spv.to_numpy()[g]).mean()), "| ratio of means", float(spc.to_numpy()[g].mean() / spv.to_numpy()[g].mean()))
print("mean signed span diff (m) on only==1 seen:", float(((spc - spv).to_numpy() * Lm)[g].mean()))
print("max abs col diff, any row:", float(np.abs(c[cols].to_numpy() - v[cols].to_numpy()).max()))

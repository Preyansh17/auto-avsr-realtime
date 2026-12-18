import sys, numpy as np, pandas as pd
sys.path.insert(0, "repo/src")
from speed_from_map import resample
from pathlib import Path
D = Path("data")
tr = pd.read_csv(D/"train.csv").set_index("clip_id")
L = {t: resample(D, t)[1] for t in tr.track.unique()}
z = np.load("preds/audio_speed/test_speed.npz")
dist = {c: float(z["speed"][z["offsets"][i]:z["offsets"][i+1]].astype(np.float64).sum()*0.02) for i, c in enumerate(z["clip_ids"])}
ex = pd.read_csv("preds/end_stack/overlap_detect.csv").set_index("clip_id")
s = pd.read_csv("preds/sub/sub_v4h_endstack3.csv").set_index("clip_id")
ch = pd.read_csv("preds/test_chains/chains_test.csv").set_index("clip_id")
r = ex[["track"]].join(s[["fraction_start","fraction_end"]])
r["span"] = [((b-a)%1)*L[t] for a,b,t in zip(r.fraction_start, r.fraction_end, r.track)]
r["aud"] = 0.995*r.index.map(dist); r["lr"] = np.log(r.aud/r.span)
r["exact"] = ex.score >= 0.995
r["chain"] = ch.chain.reindex(r.index)
# propagate exact flag to chain: chain touches a train lap
r["chain_exact"] = r.groupby("chain").exact.transform("max").fillna(r.exact).astype(bool)
print("rows", len(r), "in chains", r.chain.notna().sum(), "chains", r.chain.nunique())
for k, g in r.groupby("chain_exact"):
    print("chain touches train lap" if k else "test-only", len(g), "median ratio %.4f" % np.exp(g.lr.median()), "IQR", np.exp(g.lr.quantile([.25,.75])).round(4).tolist())
c = r.dropna(subset=["chain"])
c = c[c.groupby("chain").lr.transform("size") >= 3]
m = c.groupby("chain").lr.transform("mean")
print("chains>=3:", c.chain.nunique(), "clips", len(c))
print("sd log-ratio total %.4f, within-chain %.4f, sd of chain means %.4f" % (c.lr.std(), (c.lr - m).std(), c.groupby("chain").lr.mean().std()))
# leave-one-out chain calibration: correct each clip with mean of OTHER clips in chain
n = c.groupby("chain").lr.transform("size"); loo = (m*n - c.lr)/(n-1)
print("|aud-span| med before %.1f  after LOO chain calib %.1f" % ((c.aud-c.span).abs().median(), (c.aud*np.exp(-loo) - c.span).abs().median()))
print("by track before/after:"); c = c.assign(e0=(c.aud-c.span).abs(), e1=(c.aud*np.exp(-loo)-c.span).abs())
print(c.groupby("track")[["e0","e1"]].median().round(1).T.to_string())

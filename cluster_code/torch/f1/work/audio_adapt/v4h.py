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
def span(df): return pd.Series([((b-a)%1)*L[t] for a,b,t in zip(df.fraction_start, df.fraction_end, df.track)], index=df.index)
v3 = pd.read_csv("bundle/v3_bundle/sub_v3_a1r2_overlap_geo05ref.csv").set_index("clip_id").loc[ex.index]
v4h = pd.read_csv(sys.argv[1]).set_index("clip_id").loc[ex.index]
r = pd.DataFrame({"track": ex.track, "exact": ex.score >= 0.995, "a1": span(v3), "h": span(v4h)})
r["aud"] = 0.995 * r.index.map(dist)
r = r[~r.exact]
dA = r.aud - r.a1; dH = r.h - r.a1
print("non-exact seen test", len(r))
print("median aud/a1 %.4f  aud/v4h %.4f  v4h/a1 %.4f" % ((r.aud/r.a1).median(), (r.aud/r.h).median(), (r.h/r.a1).median()))
print("|aud-a1| %.1f  |aud-v4h| %.1f" % (dA.abs().median(), (r.aud-r.h).abs().median()))
print("corr(v4h-a1, aud-a1) = %.3f ; slope = %.3f" % (dH.corr(dA), np.polyfit(dA.clip(-60,60), dH, 1)[0]))
print("per track median aud/a1, v4h/a1:")
print(r.assign(ra=r.aud/r.a1, rh=r.h/r.a1).groupby("track")[["ra","rh"]].median().round(3).T)

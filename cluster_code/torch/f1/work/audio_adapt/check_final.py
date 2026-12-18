import numpy as np, pandas as pd
def D(p):
    z = np.load(p); o = z["offsets"]; s = z["speed"].astype(np.float32)
    return pd.Series([0.995*0.02*s[o[i]:o[i+1]].sum() for i in range(len(o)-1)], index=z["clip_ids"])
new, old = D("preds/audio_adapt/test_speed.npz"), D("preds/audio_speed/test_speed.npz")
lab = pd.read_csv("work/audio_adapt/labels.csv").set_index("clip_id")
un = pd.read_csv("bundle/openset_test.csv").clip_id if False else None
for nm, d in (("old", old), ("new", new)):
    e = d.reindex(lab.index) - lab.span
    print(nm, "seen test-only (in-sample) |err| med %.1f bias %+.1f" % (e[lab.only==1].abs().median(), e[lab.only==1].median()))
dt = pd.read_csv("preds/drive_pr_ts/drive_test.csv") if __import__("os").path.exists("preds/drive_pr_ts/drive_test.csv") else None
ids = dt.clip_id if dt is not None else new.index.difference(lab.index)
r = (new.reindex(ids) / old.reindex(ids)).dropna()
print("unseen clips n", len(r), "new/old dist ratio median %.4f IQR %.4f-%.4f" % (r.median(), r.quantile(.25), r.quantile(.75)))
if dt is not None and "track" in dt:
    print((new.reindex(dt.clip_id).values / old.reindex(dt.clip_id).values).__class__)
    print(pd.Series(new.reindex(dt.clip_id).values / old.reindex(dt.clip_id).values, index=dt.track.values).groupby(level=0).median().round(4).to_string())

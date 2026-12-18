# Compare model adaptation (val_rows.csv) with the global LOTO scale on the same eval clips.
import numpy as np, pandas as pd
r = pd.read_csv("preds/audio_adapt/val_rows.csv")
lab = pd.read_csv("work/audio_adapt/labels.csv").set_index("clip_id")
r["span"] = lab.span.reindex(r["clip"]).to_numpy()
raw = r[r["var"] == "raw"].copy()
raw["aud"] = raw.e + raw.span
glob = []
for tk, g in raw.groupby("track"):
    f = raw[raw.track != tk]
    glob.append(g.aud / np.median(f.aud / f.span) - g.span)
raw["e"] = pd.concat(glob)
raw["var"] = "global"
r = pd.concat([r, raw[r.columns]])
def s(x): return pd.Series({"n": len(x), "abs": x.e.abs().median(), "bias": x.e.median(), "p90": x.e.abs().quantile(.9)})
print(r.groupby("var").apply(s).round(1).to_string())
print(r.assign(a=r.e.abs()).groupby(["track", "var"]).a.median().unstack().round(1).to_string())

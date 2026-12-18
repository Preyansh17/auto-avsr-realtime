import sys, numpy as np, pandas as pd
sys.path.insert(0, "repo/src")
from speed_from_map import resample
from pathlib import Path
D = Path("data")
ex = pd.read_csv("preds/end_stack/overlap_detect.csv").set_index("clip_id")
print(ex.head(3)); print(ex.score.describe())
fo = pd.read_csv("repo/splits/folds.csv").set_index("clip_id")
tr = pd.read_csv(D/"train.csv").set_index("clip_id")
z = np.load("preds/audio_speed/test_speed.npz")
dist = {c: float(z["speed"][z["offsets"][i]:z["offsets"][i+1]].astype(np.float64).sum()*0.02) for i, c in enumerate(z["clip_ids"])}
sub = pd.read_csv("bundle/v3_bundle/sub_v3_a1r2_overlap_geo05ref.csv").set_index("clip_id")
L = {t: resample(D, t)[1] for t in tr.track.unique()}
e = ex[ex.score >= 0.995].join(sub[["fraction_start","fraction_end"]])
e["span"] = [((b-a)%1)*L[t] for a,b,t in zip(e.fraction_start, e.fraction_end, e.track)]
e["aud"] = 0.995*e.index.map(dist); e["ratio"] = e.aud/e.span
if e.best.astype(str).str.len().median() > 10:
    e["bfold"] = fo.fold.reindex(e.best).to_numpy()
    print(e.groupby(e.bfold == -1).ratio.describe())

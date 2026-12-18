import sys; sys.path.insert(0, "repo/src")
import pandas as pd, numpy as np
from pathlib import Path
from submission import validate
from speed_from_map import resample
src, out = sys.argv[1], sys.argv[2]
g = pd.read_csv(src).set_index("clip_id")
f = pd.read_csv("preds/sub/sub_v4f_unseen_pseudo.csv").set_index("clip_id")
c = pd.read_csv("preds/sub/sub_v4c_drive_refine.csv").set_index("clip_id")
d = pd.read_csv("preds/end_stack/overlap_detect.csv").set_index("clip_id")
ov = d.index[d.score >= 0.995]
cols = [x for x in f.columns if x != "track"]
assert (g.index == f.index).all() and (g.track == f.track).all()
g.loc[ov, cols] = c.loc[ov, cols]
un = ~g.track.isin(set(d.track))
print("unseen rows identical to v4f:", np.allclose(g.loc[un, cols].to_numpy(float), f.loc[un, cols].to_numpy(float)))
L = {t: resample(Path("data"), t)[1] for t in d.track.unique()}
s = g.index[~un]
mv = ((g.loc[s].fraction_start - f.loc[s].fraction_start + 0.5) % 1 - 0.5).abs() * g.loc[s].track.map(L)
print("seen fs moved vs v4f: median %.2f m p90 %.2f m; overlap rows kept at v4c %d" % (mv.median(), mv.quantile(.9), len(ov)))
g.reset_index().to_csv(out, index=False, float_format="%.6f")
errs = validate(pd.read_csv(out), pd.read_csv("data/sample_submission.csv"))
print("validator:", errs if errs else "OK")

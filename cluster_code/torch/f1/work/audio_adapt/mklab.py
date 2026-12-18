import sys, numpy as np, pandas as pd
sys.path.insert(0, "repo/src")
from speed_from_map import resample
from pathlib import Path
D = Path("data")
tr = pd.read_csv(D/"train.csv")
L = {t: resample(D, t)[1] for t in tr.track.unique()}
ex = pd.read_csv("preds/end_stack/overlap_detect.csv").set_index("clip_id")
ch = pd.read_csv("preds/test_chains/chains_test.csv").set_index("clip_id")
s = pd.read_csv("preds/sub/sub_v4h_endstack3.csv").set_index("clip_id").loc[ex.index]
r = pd.DataFrame({"track": ex.track})
r["span"] = [((b-a)%1)*L[t] for a,b,t in zip(s.fraction_start, s.fraction_end, r.track)]
r["exact"] = ex.score >= 0.995; r["chain"] = ch.chain.reindex(r.index)
touch = r.groupby("chain").exact.transform("max").fillna(r.exact).astype(bool)
r["only"] = (~touch).astype(int)
r.reset_index()[["clip_id","track","span","only"]].to_csv("work/audio_adapt/labels.csv", index=False)
print(r.only.value_counts())

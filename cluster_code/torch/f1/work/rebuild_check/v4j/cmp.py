import pandas as pd, numpy as np
a=pd.read_csv("preds/sub/sub_v4h_endstack3.csv").set_index("clip_id")
b=pd.read_csv("preds/sub/sub_v4h_ts.csv").set_index("clip_id")
c=pd.read_csv("preds/end_stack/sub_v4h2_3align.csv").set_index("clip_id")
d=pd.read_csv("preds/end_stack/overlap_detect.csv").set_index("clip_id")
cols=[x for x in a.columns if x!="track"]
un=~a.track.isin(set(d.track))
print("unseen rows",un.sum(),"seen",(~un).sum(), "detect tracks",len(d.track.unique()), "detect rows", len(d))
print("v4h_endstack3 vs v4h_ts seen max|diff|", np.abs(a.loc[~un,cols].values-b.loc[~un,cols].values).max())
print("v4h_endstack3 vs v4h_ts unseen max|diff|", np.abs(a.loc[un,cols].values-b.loc[un,cols].values).max())
ov=d.index[d.score>=0.995]
print("ov",len(ov), "ov in unseen", un[a.index.isin(ov)].sum() if False else un.loc[ov].sum())
nov=(~un)&(~a.index.isin(ov))
print("nonov seen: v4h2_3align vs endstack3", np.abs(a.loc[nov,cols].values-c.loc[nov,cols].values).max(), "n",nov.sum())
print("ov rows endstack3 vs v4h2_3align", np.abs(a.loc[ov,cols].values-c.loc[ov,cols].values).max())
print("dtypes", d.dtypes.to_dict())

import pandas as pd, numpy as np
W="work/rebuild_check/v4j/"
j=pd.read_csv("preds/sub/sub_v4j_unseenstack.csv")
c=pd.read_csv("preds/sub/sub_v4c_drive_refine.csv").set_index("clip_id")
v3=pd.read_csv("bundle/v3_bundle/sub_v3_a1r2_overlap_geo05ref.csv").set_index("clip_id")
d=pd.read_csv("preds/end_stack/overlap_detect.csv")
ov=d[d.score>=0.995]
assert len(ov)==638 and ov.clip_id.is_unique
tr=pd.read_csv("data/train.csv")
seen=set(tr.track)
print("tracks in detect",d.track.nunique(),"all seen:",set(d.track)<=seen, "n rows",len(d))
sub_unseen=j[~j.track.isin(seen)]
print("unseen rows in v4j",len(sub_unseen),"unseen tracks",sorted(sub_unseen.track.unique()),"ov rows in unseen tracks",ov.track.isin(set(sub_unseen.track)).sum())
x=j.merge(ov[["clip_id","score"]],on="clip_id")
assert len(x)==638
cols=["clip_id","track","score","fraction_start","fraction_end"]+[f"{a}{k}" for k in range(1,7) for a in "xy"]
assert [c_ for c_ in j.columns if c_!="score"]==[c_ for c_ in cols if c_!="score"], list(j.columns)
x=x[cols]
cc=c.loc[x.clip_id,[k for k in cols[3:]]].values
print("max|v4j - v4c| on 638:",np.abs(x[cols[3:]].values-cc).max())
print("max|v4j - v3| on 638:",np.abs(x[cols[3:]].values-v3.loc[x.clip_id,cols[3:]].values).max())
print("tracks:",x.track.nunique(), "min score", x.score.min(), "NaN", x.isna().sum().sum())
print("score >=0.995 count full file", (d.score>=0.995).sum(), "score>0.995", (d.score>0.995).sum(), "closest below", d.score[d.score<0.995].max())
x.to_csv(W+"exact_footage_638.csv",index=False)
print(len(x))

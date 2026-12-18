import pandas as pd, numpy as np
r=lambda p: pd.read_csv(p).set_index("clip_id")
v3=r("bundle/v3_bundle/sub_v3_a1r2_overlap_geo05ref.csv")
S={k:r(f"preds/sub/sub_{k}.csv") for k in ["v4a_drive","v4b_drive_span06","v4c_drive_refine","v4f_unseen_pseudo","v4h_endstack3","v4j_unseenstack"]}
d=r("preds/end_stack/overlap_detect.csv")
ov=d.index[d.score>=0.995]
cols=[c for c in v3.columns if c!="track"]
seen=v3.index[v3.track.isin(set(d.track))]
print("v3 seen n",len(seen))
for k,s in S.items():
    for nm,idx in [("ov638",ov),("seen",seen),("seen-nonov",seen.difference(ov))]:
        dd=np.abs(s.loc[idx,cols].values-v3.loc[idx,cols].values)
        print(k,nm,"max|diff vs v3| %.6g"%np.nanmax(dd),"frac rows differing %.3f"%(np.nanmax(dd,axis=1)>1e-5).mean())

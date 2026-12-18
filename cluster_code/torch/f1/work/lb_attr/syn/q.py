import numpy as np, pandas as pd
from pathlib import Path
R=Path("/scratch/pa2753/f1")
a = pd.concat([pd.read_csv(f) for f in sorted((R/"preds/align_seg2full").glob("align_*.csv"))]).drop_duplicates(["clip_id","role"])
ov = pd.read_csv(R/"preds/end_stack/overlap_detect.csv"); ex=set(ov[ov.score>=0.995].clip_id)
an=set(pd.read_csv(R/"work/anchor_v4l/anchor_info_test.csv").clip_id)
a["cls"]=np.where(a.role!="test",a.role,np.where(a.clip_id.isin(ex),"t_exact",np.where(a.clip_id.isin(an),"t_anchor","t_other")))
print(a.groupby("cls").aff1.quantile([.01,.05,.1,.25,.5,.75]).unstack().round(3))
print(a.groupby("cls").apply(lambda g: (g.aff1<0.7).mean()).round(3))
print(a[a.cls.isin(["oof","t_other"])].groupby(["track","cls"]).aff1.mean().unstack().round(2).to_string())

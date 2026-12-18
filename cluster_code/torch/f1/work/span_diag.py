import sys; sys.path.insert(0,"repo/src")
import numpy as np, pandas as pd
from pathlib import Path
from speed_from_map import resample
from submission import TRACKS
L={t:resample(Path("data"),t)[1] for t in TRACKS}
z=np.load("preds/audio_speed/test_speed.npz")
D={c:z["speed"][z["offsets"][i]:z["offsets"][i+1]].astype(np.float64).sum()*0.02*0.995 for i,c in enumerate(z["clip_ids"])}
sp={c:int(s) for c,s in zip(z["clip_ids"],z["split"])}
v3=pd.read_csv("bundle/v3_bundle/sub_v3_a1r2_overlap_geo05ref.csv").set_index("clip_id")
ho=pd.read_parquet("bundle/v3_bundle/a1_v3_refine2/holdout.parquet")
dr=pd.read_csv("preds/drive/drive_test.csv").set_index("clip_id")
def ratio(df):
    df=df[df.track.isin(L.keys())]
    span=((df.fraction_end-df.fraction_start)%1)*df.track.map(L)
    a=pd.Series({c:D[c] for c in df.index if c in D})
    r=(a/span.reindex(a.index)); return r, span, a
for name,df in [("holdout A1",ho),("test seen v3",v3.drop(dr.index)),("test unseen v3",v3.loc[dr.index]),("test unseen drive",dr)]:
    r,span,a=ratio(df)
    print(f"{name:18s} n={len(r)} audio/span median {r.median():.4f} IQR {r.quantile(.25):.4f}-{r.quantile(.75):.4f}; |audio-span| med {(a-span.reindex(a.index)).abs().median():.1f} m; mean audio dist {a.mean():.0f} m")
te=v3.drop(dr.index); te=te[te.track.isin(L.keys())]
r,_,_=ratio(te)
print(r.groupby(te.track.reindex(r.index)).median().round(3).to_dict())
c=pd.read_csv("preds/drive/test_components.csv"); print("test drive fit cols", list(c.columns)[:12])

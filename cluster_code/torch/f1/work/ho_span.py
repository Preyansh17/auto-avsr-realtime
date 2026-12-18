import sys; sys.path.insert(0,"repo/src")
import numpy as np, pandas as pd
from pathlib import Path
from metric import score
from speed_from_map import resample
from submission import TRACKS
from geo_match import QS
DATA=Path("data")
tr=pd.read_csv(DATA/"train.csv").set_index("clip_id")
p=pd.read_parquet("bundle/v3_bundle/a1_v3_refine2/holdout.parquet")
z=np.load("preds/audio_speed/test_speed.npz")
D={c:z["speed"][z["offsets"][i]:z["offsets"][i+1]].astype(np.float64).sum()*0.02*0.995 for i,c in enumerate(z["clip_ids"]) if z["split"][i]==0}
L={t:resample(DATA,t)[1] for t in TRACKS}
tel=pd.read_csv(DATA/"train_telemetry.csv",usecols=["clip_id","t_s","x_m","y_m"])
tp={}
for cid,g in tel[tel.clip_id.isin(p.index)].groupby("clip_id"):
    full=g[["x_m","y_m"]].to_numpy(); T=tr.at[cid,"duration_s"]
    tp[cid]=(np.c_[np.interp(QS*T,g.t_s,full[:,0]),np.interp(QS*T,g.t_s,full[:,1])],full)
p["track"]=p.track.fillna("none")
for c in ["fraction_start","fraction_end"]+[f"{a}{j}" for j in range(1,7) for a in "xy"]: p[c]=p[c].fillna(0.0)
print("holdout clips", len(p), "with audio", sum(c in D for c in p.index))
s0,per0=score(p,tr,L,tp)
for w in (1.0,0.8,0.6,0.5,0.4):
    q=p.copy()
    for t,g in q.groupby("track"):
        if t not in L: continue
        ids=[c for c in g.index if c in D]
        fs,fe=g.loc[ids,"fraction_start"],g.loc[ids,"fraction_end"]
        sp=((fe-fs)%1)*L[t]; new=w*sp+(1-w)*np.array([D[c] for c in ids])
        q.loc[ids,"fraction_end"]=((fs+new/L[t])%1).to_numpy()
    s,per=score(q,tr,L,tp)
    print(f"w={w}: holdout seen track-weighted {s:.4f} ({s-s0:+.4f}); s_span {per.s_span.mean():.4f}; e_span med {per.e_span[per.ok].median():.2f} m")

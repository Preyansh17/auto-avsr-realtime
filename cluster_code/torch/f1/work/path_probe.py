import sys; sys.path.insert(0,"repo/src")
import numpy as np, pandas as pd
from pathlib import Path
from metric import path_error
from submission import track_csv
QS=np.array([.25,.35,.45,.55,.65,.75])
a=pd.read_csv("bundle/a1_oof_predictions_v2.csv").set_index("clip_id")
a=a[a.track==a.true_track]
z=np.load("preds/audio_speed/speed_folds.npz"); off=z["offsets"]
SP={c:z["speed"][off[i]:off[i+1]].astype(np.float64) for i,c in enumerate(z["clip_ids"])}
a=a[a.index.isin(SP.keys())].sample(4000,random_state=0)
tel=pd.read_csv("data/train_telemetry.csv"); tel=tel[tel.clip_id.isin(a.index)]
maps={}
for t in a.track.unique():
    m=pd.read_csv(track_csv(Path("data"),t)); f=m.fraction.to_numpy(); xy=m[["x_m","y_m"]].to_numpy()
    if f[-1]<1: f=np.r_[f,1.0]; xy=np.r_[xy,xy[:1]]
    maps[t]=(f,xy)
def m2xy(t,fr):
    f,xy=maps[t]; fr=np.mod(fr,1); return np.c_[np.interp(fr,f,xy[:,0]),np.interp(fr,f,xy[:,1])]
def unwrap(fs,fe): return fe if fe>=fs else fe+1
res={k:[] for k in ["A1","A1fsfe+audio","blend50","true_fsfe+audio","true_fsfe+linear","oracle_map","A1fsfe+linear"]}
for cid,g in tel.groupby("clip_id"):
    r=a.loc[cid]; t=r.track; T=len(g)*0.02 if False else g.t_s.iloc[-1]+0.02
    tq=QS*T; six=np.c_[np.interp(tq,g.t_s,g.x_m),np.interp(tq,g.t_s,g.y_m)]
    tl=np.linalg.norm(np.diff(six,axis=0),axis=1).sum()
    v=SP[cid]; tt=np.arange(len(v)+1)*0.02; D=np.r_[0,np.cumsum(v)*0.02]; Tn=tt[-1]
    prof=np.interp(QS*Tn,tt,D)/D[-1]
    fs,fe=r.fraction_start,unwrap(r.fraction_start,r.fraction_end)
    tfs,tfe=r.true_fraction_start,unwrap(r.true_fraction_start,r.true_fraction_end)
    pa=np.c_[[r[f"x{k}"] for k in range(1,7)],[r[f"y{k}"] for k in range(1,7)]]
    pb=m2xy(t,fs+(fe-fs)*prof)
    tf=np.unwrap(g.track_fraction.to_numpy()*2*np.pi)/(2*np.pi)
    res["A1"].append(path_error(pa,six,tl)); res["A1fsfe+audio"].append(path_error(pb,six,tl))
    res["blend50"].append(path_error(0.5*pa+0.5*pb,six,tl))
    res["true_fsfe+audio"].append(path_error(m2xy(t,tfs+(tfe-tfs)*prof),six,tl))
    res["true_fsfe+linear"].append(path_error(m2xy(t,tfs+(tfe-tfs)*QS),six,tl))
    res["A1fsfe+linear"].append(path_error(m2xy(t,fs+(fe-fs)*QS),six,tl))
    res["oracle_map"].append(path_error(m2xy(t,np.interp(tq,g.t_s,tf)),six,tl))
for k,v in res.items():
    v=np.array(v); s=np.clip(1-v/0.20,0,1)
    print(f"{k:18s} e_path med {np.median(v):.4f} mean s_path {s.mean():.4f}  -> score contrib 0.5*s {0.5*s.mean():.4f}")

import sys; sys.path.insert(0,"repo/src")
import numpy as np, pandas as pd
from pathlib import Path
from metric import path_error
from submission import track_csv
from speed_from_map import resample
QS=np.array([.25,.35,.45,.55,.65,.75])
a=pd.read_csv("bundle/a1_oof_predictions_v2.csv").set_index("clip_id")
a=a[a.track==a.true_track]
z=np.load("preds/audio_speed/speed_folds.npz"); off=z["offsets"]
SP={c:z["speed"][off[i]:off[i+1]].astype(np.float64) for i,c in enumerate(z["clip_ids"])}
a=a[a.index.isin(SP.keys())].sample(5000,random_state=1)
tel=pd.read_csv("data/train_telemetry.csv",usecols=["clip_id","t_s","x_m","y_m"]); tel=tel[tel.clip_id.isin(a.index)]
maps={}
for t in a.track.unique():
    m=pd.read_csv(track_csv(Path("data"),t)); f=m.fraction.to_numpy(); xy=m[["x_m","y_m"]].to_numpy()
    if f[-1]<1: f=np.r_[f,1.0]; xy=np.r_[xy,xy[:1]]
    fd=np.linspace(0,1,20001); maps[t]=(f,xy,fd,np.c_[np.interp(fd,f,xy[:,0]),np.interp(fd,f,xy[:,1])])
def m2xy(t,fr):
    f,xy,_,_=maps[t]; fr=np.mod(fr,1); return np.c_[np.interp(fr,f,xy[:,0]),np.interp(fr,f,xy[:,1])]
def proj(t,p,fs,fe):
    _,_,fd,xyd=maps[t]; w=(fe-fs)
    cand=np.mod(np.linspace(fs-0.3*w-0.002,fe+0.3*w+0.002,3000),1)
    cx=np.c_[np.interp(cand,fd,xyd[:,0]),np.interp(cand,fd,xyd[:,1])]
    base=np.linspace(fs-0.3*w-0.002,fe+0.3*w+0.002,3000)
    return np.array([base[np.argmin(((cx-q)**2).sum(1))] for q in p])
W=[0,.3,.4,.5,.6,.7,1]
rows=[]
for cid,g in tel.groupby("clip_id"):
    r=a.loc[cid]; t=r.track; T=g.t_s.iloc[-1]+0.02; tq=QS*T
    six=np.c_[np.interp(tq,g.t_s,g.x_m),np.interp(tq,g.t_s,g.y_m)]; tl=np.linalg.norm(np.diff(six,axis=0),axis=1).sum()
    v=SP[cid]; tt=np.arange(len(v)+1)*0.02; D=np.r_[0,np.cumsum(v)*0.02]
    prof=np.interp(QS*tt[-1],tt,D)/D[-1]
    fs=r.fraction_start; fe=r.fraction_end if r.fraction_end>=fs else r.fraction_end+1
    pa=np.c_[[r[f"x{k}"] for k in range(1,7)],[r[f"y{k}"] for k in range(1,7)]]
    fa=proj(t,pa,fs,fe); fb=fs+(fe-fs)*prof
    # anchored: LSQ fit c0+c1*prof to A1 fractions
    c1,c0=np.polyfit(prof,fa,1); fc=c0+c1*prof
    Lm=maps[t]; rec=dict(clip=cid,track=t,agree=abs(D[-1]*0.995-(fe-fs)*0)/1)
    for w in W: rec[f"w{w}"]=path_error(m2xy(t,w*fb+(1-w)*fa),six,tl)
    rec["xy50"]=path_error(0.5*pa+0.5*m2xy(t,fb),six,tl)
    rec["anch"]=path_error(m2xy(t,fc),six,tl)
    for w in (.3,.5,.7): rec[f"anch{w}"]=path_error(m2xy(t,w*fc+(1-w)*fa),six,tl)
    rec["projA1"]=path_error(m2xy(t,fa),six,tl)
    rows.append(rec)
d=pd.DataFrame(rows)
for k in [c for c in d.columns if c not in ("clip","track","agree")]:
    s=np.clip(1-d[k]/0.20,0,1); print(f"{k:8s} med {d[k].median():.4f} s_path {s.mean():.4f} track-w {s.groupby(d.track).mean().mean():.4f}")
d.to_csv("work/path_sweep.csv",index=False)

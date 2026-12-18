import sys; sys.path.insert(0,"repo/src")
import numpy as np, pandas as pd
from pathlib import Path
from speed_from_map import resample
from submission import TRACKS
L={t:resample(Path("data"),t)[1] for t in TRACKS}
tr=pd.read_csv("data/train.csv").set_index("clip_id")
z=np.load("preds/audio_speed/test_speed.npz")
D=pd.Series({c:z["speed"][z["offsets"][i]:z["offsets"][i+1]].astype(np.float64).sum()*0.02*0.995 for i,c in enumerate(z["clip_ids"])})
def span(df): return ((df.fraction_end-df.fraction_start)%1)*df.track.map(L)
rs=lambda x: 1.4826*np.median(np.abs(x-np.median(x)))
ho=pd.read_parquet("bundle/v3_bundle/a1_v3_refine2/holdout.parquet"); ho=ho[ho.track.isin(L.keys())]
ok=ho.track==tr.loc[ho.index,"track"]; ho=ho[ok]
true=span(tr.loc[ho.index].assign(track=ho.track)); A=span(ho); U=D.reindex(ho.index)
eA,eU=A-true,U-true
print(f"holdout: sd_A {rs(eA):.2f} sd_U {rs(eU):.2f} sd_diff {rs(U-A):.2f} corr {np.corrcoef(eA,eU)[0,1]:.3f}")
for w in (1,.8,.6,.5): print(f"  w={w} |err| med {np.median(np.abs(w*A+(1-w)*U-true)):.2f}")
v3=pd.read_csv("bundle/v3_bundle/sub_v3_a1r2_overlap_geo05ref.csv").set_index("clip_id")
dr=pd.read_csv("preds/drive/drive_test.csv").set_index("clip_id")
te=v3.drop(dr.index); te=te[te.track.isin(L.keys())]
A=span(te); U=D.reindex(te.index); r=(U/A).groupby(te.track).median()
Uc=U/te.track.map(r)
dA=rs(eA); d=rs(Uc-A); vU=max(d**2-dA**2,1e-6)
print(f"test: sd_diff raw {rs(U-A):.2f} after per-track ratio corr {d:.2f}; implied sd_U_test {vU**.5:.2f} (holdout {rs(eU):.2f}); optimal w_A {vU/(vU+dA**2):.2f}")
print("by duration tercile sd_diff corr:", [round(rs((Uc-A)[g]),2) for g in np.array_split(te.sort_values("fraction_start").index,1)])

import sys, numpy as np, pandas as pd
sys.path.insert(0,"/scratch/pa2753/f1/repo/src")
from speed_from_map import resample
R="/scratch/pa2753/f1"; F=R+"/work/lb_fix"
v4m=pd.read_csv(R+"/preds/sub/sub_v4m_anchor.csv").set_index("clip_id")
lab=pd.read_csv(R+"/work/audio_adapt/labels.csv").set_index("clip_id")
ov=pd.read_csv(R+"/preds/end_stack/overlap_detect.csv")
print(ov.columns.tolist(), len(ov))
sc=[c for c in ov.columns if 'score' in c][0]; idc=ov.columns[0]
exact=set(ov[idc][ov[sc]>=0.995])
print("exact",len(exact))
only=set(lab.index[lab.only==1])
L={t:resample(R+"/data",t)[1] for t in v4m.track.unique() if t in set(lab.track)}
xs=[f"x{i}" for i in range(1,7)]; ys=[f"y{i}" for i in range(1,7)]
def rep(name,p,ctrl=None):
    s=pd.read_csv(p).set_index("clip_id")
    print("\n==",name,p, "rows",len(s),"order same",list(s.index)==list(v4m.index),"cols same",list(s.columns)==list(v4m.columns),"nan",int(s.isna().sum().sum()))
    s=s.loc[v4m.index]
    cols=list(v4m.columns[1:])
    ch=(np.abs(s[cols].values-v4m[cols].values)>1e-6).any(1)
    ids=v4m.index[ch]
    unseen=[c for c in ids if c not in lab.index]
    print("changed rows",ch.sum(),"| in only==1:",sum(c in only for c in ids),"| only==0 seen:",sum((c in lab.index) and c not in only for c in ids),"| unseen/other:",len(unseen),"| exact among changed:",sum(c in exact for c in ids), "| only==1 exact:",len(only&exact),"| only1 unchanged:",len(only-set(ids)))
    for nm,grp in [("only1 nonexact changed",[c for c in ids if c in only and c not in exact])]:
        d=[];
        for c in grp:
            a=s.loc[c];b=v4m.loc[c]
            dd=np.hypot(a[xs].values.astype(float)-b[xs].values.astype(float),a[ys].values.astype(float)-b[ys].values.astype(float))
            d.append(dd)
        d=np.array(d)
        if len(d)==0:
            print('none'); continue
        def q(x): return "med %.2f p90 %.2f max %.1f"%(np.median(x),np.percentile(x,90),x.max())
        print(nm,len(grp),"start",q(d[:,0]),"| end",q(d[:,5]),"| path pts 2-5",q(d[:,1:5].ravel()),"| mean all pts med %.2f"%np.median(d.mean(1)))
        # span change
        sp=[]
        for c in grp:
            for_a=((s.loc[c].fraction_end-s.loc[c].fraction_start)%1)*L[v4m.loc[c].track]
            for_b=((v4m.loc[c].fraction_end-v4m.loc[c].fraction_start)%1)*L[v4m.loc[c].track]
            sp.append(for_a/for_b-1)
        sp=np.abs(sp);print("span rel change med %.4f p90 %.4f"%(np.median(sp),np.percentile(sp,90)))
for n,p in [("ctrl_abn","abn/ctrl/sub_final.csv"),("abn","abn/sub_v4n_abn.csv"),("ctrl_aff","aff/ctrl/sub_final.csv"),("aff","aff/aff/sub_final.csv"),("ctrl_w","w/c_final.csv"),("w","w/sub_v4n_w.csv")]:
    rep(n,F+"/"+p)

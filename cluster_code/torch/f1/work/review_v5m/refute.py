import sys, hashlib, unicodedata
import numpy as np, pandas as pd
R="/scratch/pa2753/f1"
E=R+"/work/addons/eval/"
fo=pd.read_csv(R+"/repo_b/splits/folds.csv").set_index("clip_id")
nfc=lambda s: unicodedata.normalize("NFC",s)
def md(f): return hashlib.md5(open(f,"rb").read()).hexdigest()[:8]
print("shape_w1.0 vs plain-name perclip same?", md(E+"perclip_span2_sift_shape_ho.csv"), md(E+"perclip_span2_sift_shape_w1.0_ho.csv"))
def load(n,s):
    return pd.read_csv(E+f"perclip_{n}_{s}.csv",index_col=0)
def tw(sc,trk): return pd.Series(sc).groupby(trk).mean().mean()
rng=np.random.default_rng(12345)
def boot(d,trk,lap,B=3000):
    laps=pd.Series(np.arange(len(d))).groupby(lap).apply(lambda s:s.to_numpy()); ks=list(laps.index)
    out=[]
    for _ in range(B):
        ix=np.concatenate([laps[k] for k in rng.choice(ks,len(ks))])
        out.append(pd.Series(d[ix]).groupby(trk[ix]).mean().mean())
    return np.percentile(out,[2.5,97.5]), np.std(out)
res={}
for s in ("oof","ho"):
    b=load("base",s)
    print("==",s,len(b),"base tw %.5f"%tw(b.score.values,b.track.values))
    lap=fo.reindex(b.index).lap_id.astype(str).to_numpy(); fold=fo.reindex(b.index).fold.to_numpy()
    for n in ["span2","sift","shape_w1.0","dt0","span2_sift","span2_sift_shape_w1.0","span2_sift_noshape"]:
        try: c=load(n if n!="shape_w1.0" else "base_shape_w1.0",s)
        except Exception as e: print(n,"missing"); continue
        c=c.reindex(b.index); d=(c.score-b.score).values; trk=b.track.values
        ci,sd=boot(d,trk,lap)
        dl=tw(c.score.values,trk)-tw(b.score.values,trk)
        pt=pd.Series(d).groupby(trk).mean()
        extra=""
        if s=="oof": extra=" folds "+" ".join("%.2f"%(1e3*pd.Series(d)[fold==k].groupby(trk[fold==k]).mean().mean()) for k in sorted(set(fold)))
        print("  %-24s delta %+.5f CI[%+.5f,%+.5f] sd %.5f estLB %+.5f tracks>0 %d/%d  s_start %+.5f s_span %+.5f s_path %+.5f%s"%(n,dl,ci[0],ci[1],sd,dl*20/23,(pt>0).sum(),len(pt),(c.s_start-b.s_start).groupby(trk).mean().mean(),(c.s_span-b.s_span).groupby(trk).mean().mean(),(c.s_path-b.s_path).groupby(trk).mean().mean(),extra))
        if n=="span2_sift_shape_w1.0": res[s]=pt
# per-track deltas for final arm ho
print("ho per-track delta (x1e3):"); print((res["ho"]*1e3).round(2).to_dict())
print("oof per-track delta (x1e3):"); print((res["oof"]*1e3).round(2).to_dict())
# holdout in rows: contains exact-footage? 
ho=load("base","ho"); print("holdout laps",fo.reindex(ho.index).lap_id.nunique())
# refined est-LB: changed-share per track in the actual submission
sub=pd.read_csv(R+"/work/addons/out_span2_sift_shape_xa/sub_v5m.csv"); v5=pd.read_csv(R+"/preds/a1_mlpe/v5m_sub_v5m.csv")
vals=[c for c in sub.columns if c not in("clip_id","track")]
chg=(sub[vals].values!=v5[vals].values).any(1)
sh=pd.Series(chg).groupby(sub.track.values).mean()
dho=res["ho"]; doof=res["oof"]
for nm,dd in (("ho",dho),("oof",doof)):
    tot=sum(sh.get(t,0)*dd[t] for t in dd.index)/23
    print("refined est-LB (track delta x share of rows changed) from",nm,"%+.5f"%tot, " naive %+.5f"%(dd.sum()/23))
# test-side shift magnitude vs holdout shift magnitude
hb=pd.read_csv(R+"/work/addons/base/ho.csv").set_index("clip_id"); hc=pd.read_csv(R+"/work/addons/span2_sift/ho_shape_w1.0.csv").set_index("clip_id").reindex(hb.index)
P=[f"{a}{k}" for k in range(1,7) for a in "xy"]
def pshift(a,b): 
    return np.sqrt((a[P[0::2]].values-b[P[0::2]].values)**2+(a[P[1::2]].values-b[P[1::2]].values)**2).max(1)
x=pshift(hb,hc); print("holdout max-pt shift median %.2f p90 %.2f max %.2f"%(np.median(x),np.percentile(x,90),x.max()))
a=sub.set_index("clip_id"); b=v5.set_index("clip_id"); m=chg
y=pshift(a[m.astype(bool)] if False else a[chg],b[chg]); print("test max-pt shift median %.2f p90 %.2f max %.2f"%(np.median(y),np.percentile(y,90),y.max()))
# test fractions: length-weighted end shift in m not available; use fraction deltas
for nm,(p,q) in (("ho",(hb,hc)),("test",(a[chg],b[chg]))):
    print(nm,"|d end frac| med %.2e p90 %.2e ; |d start| med %.2e"%(np.median(np.abs(p.fraction_end-q.fraction_end)),np.percentile(np.abs(p.fraction_end-q.fraction_end),90),np.median(np.abs(p.fraction_start-q.fraction_start))))
# consistency xa vs stacker csv
st=pd.read_csv(R+"/work/addons/span2_sift/stack_shape_w1.0.csv").set_index("clip_id")
com=a.index.intersection(st.index); com=[c for c in com if chg[a.index.get_loc(c)]]
d=np.abs(a.loc[com,"fraction_end"]-st.loc[com,"fraction_end"]); print("xa vs stacker csv, changed rows",len(com),"end frac |d| med %.1e p99 %.1e max %.1e"%(np.median(d),np.percentile(d,99),d.max()))
dp=np.sqrt((a.loc[com,P[0]]-st.loc[com,P[0]])**2+(a.loc[com,P[1]]-st.loc[com,P[1]])**2); print(" pt1 |d| m med %.2f max %.2f"%(np.median(dp),dp.max()))

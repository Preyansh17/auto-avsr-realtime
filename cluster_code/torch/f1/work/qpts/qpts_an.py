import sys, glob, numpy as np, pandas as pd
Q="/scratch/pa2753/f1/work/qpts"; AD="/scratch/pa2753/f1/work/v5m_torch/align_seg2_mlpe"
al=pd.concat([pd.read_csv(f,usecols=["clip_id","role","aff1"]) for f in sorted(glob.glob(AD+"/align_*.csv"))]).drop_duplicates(["clip_id","role"])
out=[]
def boot(d,col,n=1000):
    grp={k:g for k,g in d.groupby("lap")}; laps=np.array(list(grp)); rng=np.random.default_rng(0)
    return np.array([pd.concat([grp[x] for x in rng.choice(laps,len(laps))]).groupby("track")[col].mean().mean() for _ in range(n)])
for part,role in (("oof","oof"),("ho","ho")):
    b=pd.read_csv(f"{Q}/base/pc_{part}.csv",index_col=0); q=pd.read_csv(f"{Q}/qpts/pc_{part}.csv",index_col=0)
    assert (b.index==q.index).all() and np.allclose(b.base_score,q.base_score)
    d=pd.DataFrame({"track":b.track,"lap":b.lap.astype(str),"dsc":q.score-b.score,"dsp":q.s_path-b.s_path,"dss":q.s_start-b.s_start,"dsn":q.s_span-b.s_span,"b":b.score,"q":q.score})
    print(f"== {part}: n={len(d)} base(base stack) {b.score.groupby(b.track).mean().mean():.4f} qpts {q.score.groupby(q.track).mean().mean():.4f}")
    for col,nm in (("dsc","clip score (ends+path)"),("dsp","s_path alone"),("dss","s_start"),("dsn","s_span")):
        pt=d.groupby("track")[col].mean().mean(); bs=boot(d,col)
        print(f"  {nm}: {pt:+.5f} CI95 [{np.percentile(bs,2.5):+.5f},{np.percentile(bs,97.5):+.5f}]  est-LB(x20/23) {pt*20/23:+.5f}")
    if part=="oof":
        print("  per fold dscore:",d.assign(f=b.fold).groupby("f").dsc.mean().round(5).to_dict())
    if part=="ho":
        a=al[al.role=="ho"].set_index("clip_id").aff1; d["aff1"]=a.reindex(d.index).values
        print("  aff1 NaN:",int(d.aff1.isna().sum()))
        bins=[-1,0.5,0.65,0.75,0.85,0.92,2]
        d["band"]=pd.cut(d.aff1,bins)
        for k,g in d.groupby("band",observed=True):
            print(f"   aff1 {k}: n={len(g)} dscore {g.dsc.mean():+.5f} ds_path {g.dsp.mean():+.5f}  (frac of clips {len(g)/len(d):.2f}; track-w contribution {g.dsc.sum()/len(d):+.5f})")
    d.to_csv(f"{Q}/paired_{part}.csv")

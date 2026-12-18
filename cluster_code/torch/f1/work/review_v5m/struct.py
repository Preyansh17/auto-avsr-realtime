import sys, hashlib
import numpy as np, pandas as pd
R="/scratch/pa2753/f1"
sys.path.insert(0, R+"/repo_b/src")
from submission import validate, PATH_COLS
sample=pd.read_csv(R+"/data/sample_submission.csv")
v5=pd.read_csv(R+"/preds/a1_mlpe/v5m_sub_v5m.csv")
v4m=pd.read_csv(R+"/preds/sub/sub_v4m_anchor.csv")
ex=set(pd.read_csv(R+"/work/v5m_torch/exact_footage_638.csv").clip_id)
od=pd.read_csv(R+"/preds/end_stack/overlap_detect.csv")
ex2=set(od[od.score>=0.995].clip_id)
print("exact638", len(ex), "overlap>=0.995", len(ex2), "equal", ex==ex2)
UNS={"2025_dutch","2025_miami","2025_são_paulo"}
import unicodedata
nfc=lambda s: unicodedata.normalize("NFC",s)
for name,f in [("xa",R+"/work/addons/out_span2_sift_shape_xa/sub_v5m.csv"),("twin",R+"/work/addons/out_span2_sift_shape/sub_v5m.csv"),("torch_v5m",R+"/work/v5m_torch/sub_v5m_torch.csv")]:
    h=hashlib.md5(open(f,"rb").read()).hexdigest()
    d=pd.read_csv(f)
    print("=====",name,h)
    print("rows",len(d),"cols_equal",list(d.columns)==list(sample.columns),"order_equal",(d.clip_id.values==sample.clip_id.values).all(),"nan",int(d.isna().sum().sum()))
    print("validator:",validate(d,sample) or "OK")
    a=d.set_index("clip_id"); b=v5.set_index("clip_id").reindex(a.index)
    vals=["fraction_start","fraction_end"]+PATH_COLS
    chg=((a[vals]!=b[vals]).any(axis=1)) | (a.track!=b.track)
    unseen=a.track.map(nfc).isin(UNS)
    isex=a.index.isin(ex)
    print("changed",int(chg.sum()),"changed_unseen",int((chg&unseen).sum()),"changed_exact",int((chg&isex).sum()),"changed_seen_nonexact",int((chg&~unseen&~isex).sum()),"seen_nonexact_total",int((~unseen&~isex).sum()),"unseen n",int(unseen.sum()))
    print("track equal", (a.track==b.track).all())
    # byte-identical text check for unchanged groups
    raw=pd.read_csv(f,dtype=str).set_index("clip_id"); rawb=pd.read_csv(R+"/preds/a1_mlpe/v5m_sub_v5m.csv",dtype=str).set_index("clip_id").reindex(raw.index)
    for g,m in [("unseen",unseen),("exact",isex)]:
        print(g,"string-identical", bool((raw[m]==rawb[m]).all().all()))
    for nm,df in [("v5m",v5),(name,d)]:
        s=(df.fraction_end<df.fraction_start)
        print(" seam crossings",nm,int(s.sum()), "frac out of [0,1]",int(((df.fraction_start<0)|(df.fraction_end>1)|(df.fraction_start>1)|(df.fraction_end<0)).sum()))
    # seam crossing set difference
    s1=(a.fraction_end<a.fraction_start); s0=(b.fraction_end<b.fraction_start)
    print(" seam set differs",int((s1!=s0).sum()))
    # shift stats
    pts=np.sqrt((a[PATH_COLS[0::2]].values-b[PATH_COLS[0::2]].values)**2+(a[PATH_COLS[1::2]].values-b[PATH_COLS[1::2]].values)**2)
    mx=pts.max(1)[chg.values]
    print(" max pt shift m on changed: med %.2f p90 %.2f max %.2f"%(np.median(mx),np.percentile(mx,90),mx.max()))
    dfr=np.abs(a.fraction_end-b.fraction_end)[chg].values; ds=np.abs(a.fraction_start-b.fraction_start)[chg].values
    print(" frac end |d| med %.1e p90 %.1e max %.1e; start med %.1e max %.1e"%(np.median(dfr),np.percentile(dfr,90),dfr.max(),np.median(ds),ds.max()))
    # seam: changed rows that cross
    print(" changed rows by track:", chg.groupby(a.track).sum().to_dict())
    # vs v4m differing only on intended
    # which changed rows were anchored in v5m
    ar=pd.read_csv(R+"/repo_b/output/a1_mlpe/v5m_anchor_rows_v5l.csv")
    anch=set(ar.clip_id) if "clip_id" in ar else set()
    print(" anchored v5m rows",len(anch),"changed among anchored",int((chg & a.index.isin(anch)).sum()))

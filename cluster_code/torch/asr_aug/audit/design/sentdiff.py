import sys,os
sys.path.insert(0,"/scratch/pa2753/asr_aug/code")
import report as R, numpy as np
B="/scratch/pa2753/asr_aug/runs"
def E(model,arm):
    out={}
    for s in (1,2,3):
        d=R.load(f"{B}/{model}_{arm}_seed{s}/test_hyps.tsv")
        for k,v in d.items(): out.setdefault(k.rsplit(".",1)[0],[]).append(v["err"])
    return {k:np.mean(v) for k,v in out.items()}
for model,arm in (("nemotron","M0.5"),("whisper","D0.5"),("whisper","A0.5"),("whisper","M0.5")):
    r=E(model,"R"); a=E(model,arm)
    diffs=sorted(((a[k]-r[k]),k[:45]) for k in r)
    nz=[d for d in diffs if abs(d[0])>1e-9]
    print(model,arm,"total diff (mean errs)", round(sum(d for d,_ in diffs),2), "sentences changed", len(nz), "better",sum(d<0 for d,_ in nz),"worse",sum(d>0 for d,_ in nz))
    print("   top better:", [(round(d,2),k) for d,k in diffs[:4]])
    print("   top worse:", [(round(d,2),k) for d,k in diffs[-3:]])

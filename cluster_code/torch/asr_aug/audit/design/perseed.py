import sys, os, statistics, itertools
sys.path.insert(0,"/scratch/pa2753/asr_aug/code")
import report as R
import numpy as np
B="/scratch/pa2753/asr_aug/runs"
model=sys.argv[1]; arms=sys.argv[2].split(",")
out={}
for a in arms:
    for s in (1,2,3):
        d=f"{B}/{model}_{a}_seed{s}"
        t=R.load(f"{d}/test_hyps.tsv")
        v=R.load(f"{d}/val_hyps.tsv") if os.path.exists(f"{d}/val_hyps.tsv") else None
        out[(a,s)]=(t,v)
    tw=[100*R.wer(out[(a,s)][0].values()) for s in (1,2,3)]
    vw=[100*R.wer(out[(a,s)][1].values()) if out[(a,s)][1] else float("nan") for s in (1,2,3)]
    print(f"{a:5s} test {[round(x,2) for x in tw]} mean {np.mean(tw):.2f} sd {np.std(tw,ddof=1):.2f} | val {[round(x,2) for x in vw]}")
# pooled within-arm sd
sds=[]
for a in arms:
    tw=[100*R.wer(out[(a,s)][0].values()) for s in (1,2,3)]
    sds.append(np.var(tw,ddof=1))
print("pooled within-arm sd (test):", round(float(np.sqrt(np.mean(sds))),2), "over", len(arms), "arms, df", 2*len(arms))
t0=out[(arms[0],1)][0]
print("test words:", sum(r["n"] for r in t0.values()), "sentences", len(t0))

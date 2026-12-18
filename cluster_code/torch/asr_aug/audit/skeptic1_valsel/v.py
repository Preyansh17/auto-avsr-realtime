import sys, statistics
sys.path.insert(0, "/scratch/pa2753/asr_aug/code")
import report as R
B="/scratch/pa2753/asr_aug/runs"
for a in ["R","S","M0.5","M1","M2","M4","A0.5","B0.5","D0.5"]:
    v=[]
    for s in (1,2,3):
        d=R.load(f"{B}/whisper_{a}_seed{s}/val_hyps.tsv"); w=100*R.wer(d.values()); v.append(w)
        print(a,s,round(w,3),sum(r["n"] for r in d.values()),len(d))
    print(a,"mean",round(statistics.mean(v),3))

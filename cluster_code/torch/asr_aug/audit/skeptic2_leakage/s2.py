import sys, os, csv, glob
sys.path.insert(0, "/scratch/pa2753/asr_aug/code"); sys.path.insert(0, "/home/pa2753/auto-avsr-realtime")
from asr_baselines.metrics import compute_wer_cer, normalize, _levenshtein
R="/scratch/pa2753/asr_aug/runs/"
def load(p):
    rows=[l.rstrip("\n").split("\t") for l in open(p)]
    rows=[r for r in rows if len(r)>=3 and r[0]!="path"]
    return rows
def wer(p):
    rows=load(p); return 100*compute_wer_cer([r[1] for r in rows],[r[2] for r in rows])["wer"], len(rows)
for arm in ["R","S","M0.5","M1","M2","M4","A0.5","B0.5","D0.5"]:
    out=[]
    for s in (1,2,3):
        d=f"{R}whisper_{arm}_seed{s}/"
        v=wer(d+"val_hyps.tsv") if os.path.exists(d+"val_hyps.tsv") else (None,0)
        t=wer(d+"test_hyps.tsv") if os.path.exists(d+"test_hyps.tsv") else (None,0)
        out.append((v,t))
    vs=[o[0][0] for o in out]; ts=[o[1][0] for o in out]
    fmt=lambda xs: " ".join(f"{x:.2f}" if x is not None else "NA" for x in xs)
    ok=all(x is not None for x in vs+ts)
    print(arm, "val", fmt(vs), "mean %.2f"%(sum(vs)/3) if ok else "", "| test", fmt(ts), "mean %.2f"%(sum(ts)/3) if ok else "", [o[0][1] for o in out],[o[1][1] for o in out])

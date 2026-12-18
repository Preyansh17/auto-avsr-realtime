import sys, os, collections, json
sys.path.insert(0,"/scratch/pa2753/asr_aug/code")
import report as R
import numpy as np
B="/scratch/pa2753/asr_aug/runs"
v=R.load(f"{B}/whisper_R_seed1/val_hyps.tsv"); t=R.load(f"{B}/whisper_R_seed1/test_hyps.tsv")
import csv
# train texts from a train.csv: get from whisper_R train? R is symlink, use M0.5 train.csv real rows? Use real hyps? Use SPM decode
import sentencepiece as spm
sp=spm.SentencePieceProcessor(model_file="/home/pa2753/auto-avsr-realtime/spm/spm_unigram_1023.model")
def texts(p):
    out=[]
    for l in open(p):
        parts=l.rstrip("\n").split(",")
        ids=[int(x) for x in parts[-1].split()]
        out.append(R.normalize(sp.decode(ids)))
    return out
L="/scratch/pa2753/avsr_realtime/labels/splitv1/merged"
tr=texts(f"{L}/train_spm1023.csv")
trset=set(tr); trw=set(w for s in tr for w in s.split())
syn=[]
for f in ("synth_kept_A","synth_kept_B","synth_durkept_A","synth_durkept_B"):
    syn+=texts(f"/scratch/pa2753/asr_aug/data/{f}.csv")
synw=set(w for s in syn for w in s.split())
vs={u:" ".join(r["ref"]) for u,r in v.items()}
ts={u:" ".join(r["ref"]) for u,r in t.items()}
print("val n",len(vs),"words",sum(r["n"] for r in v.values()))
print("val sentences verbatim in real train:",sum(s in trset for s in vs.values()), "distinct:",len(set(vs.values())), "distinct in train:", len(set(vs.values())&trset))
print("test verbatim in train:",sum(s in trset for s in ts.values()))
but=[u for u,s in vs.items() if "but" in s.split()]
print("val sents with but:",len(but), "but in real train words:", "but" in trw, "but in synth words:", "but" in synthw if False else "but" in synw)
vo=collections.Counter(w for s in vs.values() for w in s.split() if w not in trw)
print("val OOV-wrt-train tokens:",vo)
to=collections.Counter(w for s in ts.values() for w in s.split() if w not in trw)
print("test OOV-wrt-train tokens:",to)
print("synthetic sents equal to a val sentence:", len(set(syn)&set(vs.values())), "to a test sentence:", len(set(syn)&set(ts.values())))
# test sentences: how many distinct, how many test sentences share their text with each other
print("test distinct sentences:",len(set(ts.values())))
for arm in ["R","S","M0.5","M1","M2","M4","A0.5","B0.5","D0.5"]:
    eb=en=0; tot=0; hit=0; nb=0
    for s in (1,2,3):
        vv=R.load(f"{B}/whisper_{arm}_seed{s}/val_hyps.tsv")
        tot+=sum(r["err"] for r in vv.values())
        eb+=sum(vv[u]["err"] for u in but)
        hit+=sum("but" in vv[u]["hyp"] for u in but); nb+=len(but)
    print(f"{arm:5s} val errors total {tot} on but-sentences {eb} ({100*eb/max(tot,1):.0f}%) but-hit {hit}/{nb}")

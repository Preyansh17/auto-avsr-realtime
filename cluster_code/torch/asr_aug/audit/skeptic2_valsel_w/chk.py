import re,glob,os,ast
B="/scratch/pa2753/asr_aug"
import sys; sys.path.insert(0,"/home/pa2753/auto-avsr-realtime"); from asr_baselines.metrics import normalize as N
def wer_tsv(p):
    import jiwer
    refs=[];hyps=[]
    for l in open(p):
        x=l.rstrip("\n").split("\t")
        if len(x)<3 or x[0]=="path": continue
        refs.append(N(x[1]));hyps.append(N(x[2]) or "<e>")
    o=jiwer.process_words(refs,hyps)
    return (o.substitutions+o.deletions+o.insertions)/sum(len(r.split()) for r in refs)
res={}
for arm in ["S","M0.5","M1","M2","M4","A0.5","B0.5","D0.5"]:
  for s in (1,2,3):
    f=glob.glob(f"{B}/logs/aug_w_{arm}_s{s}_*.out")[0]
    t=open(f).read()
    ev=[float(m) for m in re.findall(r"\x27eval_wer\x27: ([0-9.e-]+), \x27eval_cer\x27: [0-9.e-]+, \x27eval_runtime",t)]
    fv=float(re.search(r"Final val: .*?\x27eval_wer\x27: ([0-9.]+)",t).group(1))
    n40=re.findall(r"N=40  WER=([0-9.]+).*?words=(\d+)",t)
    mn=min(ev); ties=sum(1 for e in ev if abs(e-mn)<1e-9); first=ev.index(mn)+1
    vt=wer_tsv(f"{B}/runs/whisper_{arm}_seed{s}/val_hyps.tsv")
    res[(arm,s)]=(fv,vt)
    print(f"{arm:5s} s{s} nep={len(ev)} min={mn:.4f} ep={first} ties={ties} final={fv:.4f} n40={n40} valtsv={vt:.4f}", "MISMATCH" if abs(fv-vt)>1e-6 else "")
import statistics as st
for arm in ["M0.5","M1","M2","M4"]:
  print(arm,"trainer",round(100*st.mean(res[(arm,s)][0] for s in (1,2,3)),3),"tsv",round(100*st.mean(res[(arm,s)][1] for s in (1,2,3)),3))

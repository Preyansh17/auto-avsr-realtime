import sys
sys.path.insert(0,"/scratch/pa2753/asr_aug/code")
import report as R, numpy as np, sentencepiece as spm
B="/scratch/pa2753/asr_aug/runs"
sp=spm.SentencePieceProcessor(model_file="/home/pa2753/auto-avsr-realtime/spm/spm_unigram_1023.model")
L="/scratch/pa2753/avsr_realtime/labels/splitv1/merged/train_spm1023.csv"
tr=set(R.normalize(sp.decode([int(x) for x in l.rstrip().split(",")[-1].split()])) for l in open(L) if l.strip())
v0=R.load(f"{B}/whisper_R_seed1/val_hyps.tsv")
allu=list(v0); but=[u for u in allu if "but" in v0[u]["ref"]]; intr=[u for u in allu if " ".join(v0[u]["ref"]) in tr]
subsets={"all":allu,"no_but":[u for u in allu if u not in but],"no_but_no_trainverbatim":[u for u in allu if u not in but and u not in intr],"not_trainverbatim":[u for u in allu if u not in intr]}
print({k:(len(v),sum(v0[u]["n"] for u in v)) for k,v in subsets.items()})
for arm in ["R","M0.5","M1","M2","M4"]:
    row=[]
    for k,us in subsets.items():
        w=[100*R.wer([R.load(f"{B}/whisper_{arm}_seed{s}/val_hyps.tsv")[u] for u in us]) for s in (1,2,3)]
        row.append(f"{k}={np.mean(w):.2f}")
    print(arm," ".join(row))

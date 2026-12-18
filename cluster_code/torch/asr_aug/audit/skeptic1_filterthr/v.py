import sys, csv, numpy as np, sentencepiece as spm
sys.path.insert(0, "/scratch/pa2753/asr_aug/code"); sys.path.insert(0, "/home/pa2753/auto-avsr-realtime")
import filter_synth as F
from asr_baselines.metrics import normalize
sp=spm.SentencePieceProcessor(model_file="/home/pa2753/auto-avsr-realtime/spm/spm_unigram_1023.model")
L="/scratch/pa2753/avsr_realtime/labels/splitv1/merged/train_spm1023.csv"
tr={normalize(sp.decode([int(t) for t in r[3].split()])) for r in csv.reader(open(L))}
D="/scratch/pa2753/asr_aug/data"
real=F.judge_scores(f"{D}/judge_real_val.tsv")
refs={r["path"]: normalize(r["ref"]) for r in csv.DictReader(open(f"{D}/judge_real_val.tsv"),delimiter="\t")}
vb=[p for p in real if refs[p] in tr]; nv=[p for p in real if refs[p] not in tr]
print("verbatim", len(vb))
for name,ps in (("verbatim",vb),("nonverb",nv)):
    print(name, "mean wer", round(np.mean([real[p]["wer"] for p in ps]),3), "mean cer", round(np.mean([real[p]["cer"] for p in ps]),3))
print("p95 nonverb wer/cer", np.percentile([real[p]["wer"] for p in nv],95), np.percentile([real[p]["cer"] for p in nv],95))

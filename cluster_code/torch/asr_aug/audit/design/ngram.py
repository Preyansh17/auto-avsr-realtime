import csv, sys, collections
sys.path.insert(0, "/home/pa2753/auto-avsr-realtime")
from asr_baselines.metrics import normalize
import sentencepiece as spm
sp = spm.SentencePieceProcessor(model_file="/home/pa2753/auto-avsr-realtime/spm/spm_unigram_1023.model")
L = "/scratch/pa2753/avsr_realtime/labels/splitv1/merged"
def load(split):
    return [(r[0], normalize(sp.decode([int(x) for x in r[3].split()]))) for r in csv.reader(open(f"{L}/{split}_spm1023.csv"))]
tr, va, te = load("train"), load("val"), load("test")
fc = list(csv.DictReader(open("/scratch/pa2753/asr_aug/data/filter_clips.csv")))
A = [r["norm"] for r in fc if r["pool"] == "A" and r["kept"] == "True"]
Ball = [r["norm"] for r in fc if r["pool"] == "B" and r["kept"] == "True"]
def ngr(s, n):
    w = ["<s>"] + s.split() + ["</s>"]
    return {tuple(w[i:i+n]) for i in range(len(w) - n + 1)}
for n in (2, 3):
    trn = set().union(*(ngr(t, n) for _, t in tr))
    An = collections.Counter(g for s in A for g in ngr(s, n))
    Bn = collections.Counter(g for s in Ball for g in ngr(s, n))
    for name, S in (("val", va), ("test", te)):
        novel = [(t, g) for _, t in S for g in ngr(t, n) if g not in trn]
        inA = [(t, g) for t, g in novel if g in An]
        inB = [(t, g) for t, g in novel if g in Bn]
        print(f"n={n} {name}: {len(novel)} held-out {n}-grams absent from train; {len(inA)} of them in kept pool A ({100*len(inA)/max(1,len(novel)):.0f}%), {len(inB)} in pool B")
        if n == 3:
            for t, g in inA: print(f"    A has {' '.join(g)!r} (x{An[g]}) <- {t}")

import csv, sys, os, glob, re, collections
sys.path.insert(0, "/scratch/pa2753/asr_aug/code"); sys.path.insert(0, "/home/pa2753/auto-avsr-realtime")
from report import load
B = "/scratch/pa2753/asr_aug/runs"
fc = list(csv.DictReader(open("/scratch/pa2753/asr_aug/data/filter_clips.csv")))
A = [r["norm"] for r in fc if r["pool"] == "A" and r["kept"] == "True"]
import sentencepiece as spm
from asr_baselines.metrics import normalize
sp = spm.SentencePieceProcessor(model_file="/home/pa2753/auto-avsr-realtime/spm/spm_unigram_1023.model")
L = "/scratch/pa2753/avsr_realtime/labels/splitv1/merged"
tr = [normalize(sp.decode([int(x) for x in r[3].split()])) for r in csv.reader(open(f"{L}/train_spm1023.csv"))]
def ngr(s, n=3):
    w = ["<s>"] + s.split() + ["</s>"]
    return {tuple(w[i:i+n]) for i in range(len(w) - n + 1)}
trn = set().union(*(ngr(t) for t in tr)); An = set().union(*(ngr(s) for s in A))
arms = ["R", "A0.5", "M0.5", "D0.5", "B0.5", "M1", "M4", "S"]
split = sys.argv[1]
E = {}
for arm in arms:
    per = collections.defaultdict(float)
    ds = sorted(glob.glob(f"{B}/whisper_{arm}_seed[123]"))
    for d in ds:
        for u, r in load(f"{d}/{split}_hyps.tsv").items():
            per[u] += r["err"] / len(ds)
            E.setdefault("ref", {})[u] = " ".join(r["ref"])
    E[arm] = per
grp = collections.defaultdict(lambda: collections.defaultdict(float)); nw = collections.Counter()
print("sentence".ljust(50), " ".join(f"{a:>5s}" for a in arms), " covered")
for u in sorted(E["ref"], key=lambda u: E["ref"][u]):
    ref = E["ref"][u]; cov = bool((ngr(ref) - trn) & An)
    g = "covered" if cov else "not_cov"
    nw[g] += len(ref.split())
    for a in arms: grp[g][a] += E[a][u]
    print(ref[:50].ljust(50), " ".join(f"{E[a][u]:5.2f}" for a in arms), " *" if cov else "")
for g in grp:
    print(g, f"words={nw[g]}", " ".join(f"{a}={100*grp[g][a]/nw[g]:.2f}" for a in arms))

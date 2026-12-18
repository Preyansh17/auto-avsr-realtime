import csv, sys, collections
sys.path.insert(0, "/home/pa2753/auto-avsr-realtime")
from asr_baselines.metrics import normalize
import sentencepiece as spm
sp = spm.SentencePieceProcessor(model_file="/home/pa2753/auto-avsr-realtime/spm/spm_unigram_1023.model")
L = "/scratch/pa2753/avsr_realtime/labels/splitv1/merged"
def load(split):
    out = []
    for r in csv.reader(open(f"{L}/{split}_spm1023.csv")):
        ids = [int(x) for x in r[3].split()]
        out.append((r[0], r[1], normalize(sp.decode(ids))))
    return out
tr, va, te = load("train"), load("val"), load("test")
def ed(a, b):
    n, m = len(a), len(b)
    d = list(range(m + 1))
    for i in range(1, n + 1):
        p, d[0] = d[0], i
        for j in range(1, m + 1):
            p, d[j] = d[j], min(d[j] + 1, d[j-1] + 1, p + (a[i-1] != b[j-1]))
    return d[m]
fc = list(csv.DictReader(open("/scratch/pa2753/asr_aug/data/filter_clips.csv")))
kept = collections.defaultdict(list)
for r in fc:
    if r["kept"] == "True": kept["kept_" + r["pool"]].append(r["norm"].split())
    if r["dur_kept"] == "True": kept["dur_" + r["pool"]].append(r["norm"].split())
trs = sorted({t for _, _, t in tr})
print("train rows", len(tr), "unique train sentences", len(trs))
trw = [s.split() for s in trs]
trvocab = {w for s in trw for w in s}
for name, S in (("val", va), ("test", te)):
    print(f"== {name}: rows {len(S)} unique {len({t for _,_,t in S})}; datasets {collections.Counter(d for d,_,_ in S)}")
    stats = collections.defaultdict(list)
    for d, p, t in S:
        w = t.split()
        mt = min(ed(w, x) for x in trw)
        ma = min(ed(w, x) for x in kept["kept_A"])
        mb = min(ed(w, x) for x in kept["kept_B"])
        n2a = sum(ed(w, x) <= 2 for x in kept["kept_A"])
        stats["train"].append(mt); stats["A"].append(ma); stats["B"].append(mb); stats["n2a"].append(n2a)
        stats["len"].append(len(w))
        oov = [x for x in w if x not in trvocab]
        print(f"  {d[:24]:24s} len={len(w)} d_train={mt} d_A={ma} d_B={mb} nA<=2={n2a:3d} oov={oov} | {t}")
    import statistics as st
    for k in ("train", "A", "B", "n2a", "len"):
        v = stats[k]
        print(f"  {name} {k}: mean {st.mean(v):.2f}  dist {sorted(collections.Counter(v).items())}")
    print(f"  {name} rel: mean d_A/len {st.mean(a/l for a,l in zip(stats['A'],stats['len'])):.3f}  mean d_train/len {st.mean(a/l for a,l in zip(stats['train'],stats['len'])):.3f}")

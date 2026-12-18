import csv, json, statistics
import sentencepiece as spm
sp = spm.SentencePieceProcessor(model_file="/home/pa2753/auto-avsr-realtime/spm/spm_unigram_1023.model")
L = "/scratch/pa2753/avsr_realtime/labels/splitv1/merged"
def sents(f): return [sp.decode([int(t) for t in l.split(",")[3].split()]) for l in open(f).read().splitlines() if l.strip()]
val, test, train = sents(f"{L}/val_spm1023.csv"), sents(f"{L}/test_spm1023.csv"), sents(f"{L}/train_spm1023.csv")
R = list(csv.DictReader(open("/scratch/pa2753/asr_aug/audit/synth_filter/recomputed.csv")))
kept = [r["norm"].split() for r in R if r["kept"] == "True"]
def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]
trs = set(train)
for name, S in (("val", val), ("test", test)):
    d = [min(lev(s.split(), k) for k in kept) for s in S]
    n2 = [sum(lev(s.split(), k) <= 2 for k in kept) for s in S]
    print(f"{name}: n={len(S)} in-train-sentence {sum(s in trs for s in S)}; min edit dist to kept synth: mean {statistics.mean(d):.2f} hist {dict(sorted(__import__('collections').Counter(d).items()))}; kept synth within 2 edits: mean {statistics.mean(n2):.1f}, sentences with >=1: {sum(x > 0 for x in n2)}")

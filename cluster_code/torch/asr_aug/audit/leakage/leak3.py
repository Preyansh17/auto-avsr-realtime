"""Leakage audit part 3: soft text leakage via n-gram coverage of test sentences; Higgs selection data."""
import collections, json, re, sys

D = "/scratch/pa2753/asr_aug/data"
H = "/scratch/pa2753/higgs_ft"
S = json.load(open(sys.argv[1]))["S"]
forbidden = set(json.load(open(sys.argv[1]))["forbidden"])
pools = {p: [e["norm"] for e in json.load(open(f"{D}/pool_{p}.json"))] for p in "AB"}
kept = {}
import sentencepiece as spm
sp = spm.SentencePieceProcessor(model_file="/home/pa2753/auto-avsr-realtime/spm/spm_unigram_1023.model")
for p in "AB":
    kept[p] = [sp.decode([int(t) for t in l.split(",")[3].split()]) for l in open(f"{D}/synth_kept_{p}.csv").read().splitlines() if l.strip()]


def lev(a, b):
    prev = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1]))
        prev = cur
    return prev[-1]


def ngrams(s, n):
    w = s.split()
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def cov(corpus, targets, n):
    have = set().union(*(ngrams(s, n) for s in corpus))
    tot = [g for t in targets for g in ngrams(t, n)]
    return sum(g in have for g in tot), len(tot)


test = S["test"]
known = [t for t in test if not (set(t.split()) & forbidden)]
print("test", len(test), "known-word", len(known), "unseen-word", [t for t in test if set(t.split()) & forbidden])
for n in (2, 3, 4):
    for name, corp in (("train", S["train"]), ("poolA", pools["A"]), ("poolB", pools["B"]), ("keptA", kept["A"]),
                       ("train+poolA", S["train"] + pools["A"]), ("train+keptA+keptB", S["train"] + kept["A"] + kept["B"])):
        c, t = cov(corp, known, n)
        cv, tv = cov(corp, S["val"], n)
        print(f"{n}-gram coverage of known-word TEST by {name}: {c}/{t} = {c/t:.1%}   (VAL: {cv}/{tv} = {cv/tv:.1%})")
# whole-sentence containment (test sentence appears as contiguous span inside a synthetic / train sentence)
for name, corp in (("train", S["train"]), ("poolA", pools["A"]), ("poolB", pools["B"])):
    cont = [(t, c) for t in test for c in corp if f" {t} " in f" {c} "]
    rev = [(t, c) for t in test for c in corp if f" {c} " in f" {t} "]
    print(f"test sentence contained in {name} sentence: {len(cont)} {cont[:6]}; {name} sentence contained in test: {len(rev)} {rev[:4]}")
# per test sentence: nearest train vs nearest pool A
closer = []
for t in test:
    dt = min(lev(t.split(), r.split()) for r in S["train"])
    da, best = min((lev(t.split(), r.split()), r) for r in pools["A"])
    if da < dt:
        closer.append((t, dt, da, best))
print(f"test sentences with a pool-A neighbour strictly closer than any train sentence: {len(closer)}")
for x in closer:
    print("   ", x)
# pool A sentences at ED 2 to a test sentence
e2 = [(a, t) for a in pools["A"] for t in test if lev(a.split(), t.split()) == 2]
print("pool A ED-2 (sentence, test) pairs:", len(e2))
for x in e2[:60]:
    print("   ", x)

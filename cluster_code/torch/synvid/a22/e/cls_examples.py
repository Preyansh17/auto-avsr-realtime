"""Example words per E22 word class (chain decode), counts + words only. Mirrors a22/code/e22.py band() with dd_pool freq."""
import json, re, math
from collections import Counter, defaultdict

jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
W = lambda t: re.sub(r"[^a-z' ]", " ", t.lower()).split()
NUM = set("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
          "eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand million percent "
          "first second third fourth fifth sixth seventh eighth ninth tenth".split())
SV = "/scratch/pa2753/synvid"
train = set()
for r in ("t_s3_train", "t_s3ov_train", "t_real_all"):
    for x in jl(f"{SV}/a25/split/roles/{r}.jsonl"):
        train |= set(W(x.get("transcript") or x.get("norm") or ""))
cnt = Counter(w for x in jl(f"{SV}/t2m2/text/dd_pool.jsonl") for w in W(x.get("text") or x.get("sentence") or x.get("transcript") or ""))
tot = sum(cnt.values())
z = lambda w: (math.log10(cnt[w] / tot * 1e9) if cnt[w] else 0.0)


def band(w):
    if w in NUM: return "N"
    if w not in train: return "U"
    return "S6" if z(w) >= 6 else "Slow"


def align(ref, hyp):
    n, m = len(ref), len(hyp)
    D = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1): D[i][0] = i
    for j in range(m + 1): D[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i][j] = min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    i, j, ops, ins = n, m, [None] * n, []
    while i or j:
        if i and j and D[i][j] == D[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops[i - 1] = ("ok", None) if ref[i - 1] == hyp[j - 1] else ("sub", hyp[j - 1]); i, j = i - 1, j - 1
        elif i and D[i][j] == D[i - 1][j] + 1:
            ops[i - 1] = ("del", None); i -= 1
        else:
            ins.append(hyp[j - 1]); j -= 1
    return ops, ins


L = open(f"{SV}/a22/e/listing.txt").read().splitlines()
errs, allw, insw = defaultdict(Counter), defaultdict(Counter), Counter()
for k, l in enumerate(L):
    if "\tREF  " not in l: continue
    ref = l.split("REF  ", 1)[1].split()
    ch = L[k + 2].split("CHAIN", 1)[1].rsplit("(", 1)[0].split()
    ops, ins = align(ref, ch); insw.update(ins)
    for w, o in zip(ref, ops):
        b = band(w); allw[b][w] += 1
        if o[0] != "ok": errs[b][w + " -> " + (o[1] or "(dropped)")] += 1
for b in ("S6", "U", "N", "Slow"):
    print(b, "errs", sum(errs[b].values()), "words", sum(allw[b].values()))
    print("  common in class:", [w for w, _ in allw[b].most_common(12)])
    print("  errors:", errs[b].most_common(10))
print("INS", sum(insw.values()), insw.most_common(10))

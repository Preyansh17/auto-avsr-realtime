"""Does day-to-day in-home WER follow unseen vocabulary, and how much of the unseen vocabulary would a conversational
corpus cover? (2026-11-28, Preyansh's question after 7.22.) Counts only, no transcript text. CPU, plain python.
  1. per recording day: words, words unseen in T training text (U), chain errors charged to U words vs to seen words
     (T0 soup a0.75 + chain, same alignment as e22.py), numbers, insertions.
  2. coverage of the in-home U tokens (and of the chain errors on them) by X[:532], X[:1200], X[:5000], the kept V7
     pool (a25/man/x1200_v7.jsonl) and the full raw vocabulary of SBCSAE + Taskmaster-1 (every word in the sources).
Output: stdout + a22/e/vocab_check.json."""
import glob, json, re
from collections import Counter, defaultdict
from pathlib import Path

SV = "/scratch/pa2753/synvid"; A = f"{SV}/a25"; ROLES = f"{A}/split/roles"
PRED = f"{A}/runs/T0/soup/a0.75/evaluation/a20_home.predictions.json"
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
W = lambda t: re.sub(r"[^a-z' ]", " ", t.lower()).split()
key = lambda rp: rp.split("/")[-1].removesuffix(".npz")
NUM = set("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
          "eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand million percent "
          "first second third fourth fifth sixth seventh eighth ninth tenth".split())


def align(ref, hyp):  # as e22.py
    n, m = len(ref), len(hyp); D = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1): D[i][0] = i
    for j in range(m + 1): D[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i][j] = min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    i, j, ops, ins = n, m, [None] * n, 0
    while i or j:
        if i and j and D[i][j] == D[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops[i - 1] = "ok" if ref[i - 1] == hyp[j - 1] else "sub"; i, j = i - 1, j - 1
        elif i and D[i][j] == D[i - 1][j] + 1:
            ops[i - 1] = "del"; i -= 1
        else:
            ins += 1; j -= 1
    return ops, ins, D[n][m]


train = set()
for role in ("t_s3_train", "t_s3ov_train", "t_real_all"):
    for r in jl(f"{ROLES}/{role}.jsonl"): train |= set(W(r.get("transcript") or r.get("norm") or ""))
DATE = {key(r["rel_path"]): str(r.get("date", "unknown"))[-5:] for r in jl(
    "/scratch/th3482/Dysarthric_ASR/data/patients/splits/semg3_rcv_20261109_v1/roles/dc_home_all.jsonl")}
P = json.loads(Path(PRED).read_text())
C = json.loads(Path(f"{SV}/a22/e/chain_T0.json").read_text())[PRED]
cls = lambda w: "N" if w in NUM else ("U" if w not in train else "S")

day = defaultdict(Counter); utok = []  # (word, erred) for every U token
tot = 0
for x in P:
    k = key(x["rel_path"]); d = DATE.get(k, "unknown")
    ref = x["normalized_ground_truth"].split(); hyp = C["hyp_chain"][k].split()
    ops, ins, e = align(ref, hyp); tot += e
    day[d]["clips"] += 1; day[d]["words"] += len(ref); day[d]["err"] += e; day[d]["ins"] += ins
    for w, o in zip(ref, ops):
        c = cls(w); day[d][f"{c}_words"] += 1; day[d][f"{c}_err"] += o != "ok"
        if c == "U": utok.append((w, o != "ok"))
assert tot == C["chain"] == 93, tot

# ---- corpora
X = jl(f"{SV}/a22/x/x5000.jsonl")
voc = lambda rows: {w for r in rows for w in r["text"].split()}
cov = {"X[:532]": voc(X[:532]), "X[:1200]": voc(X[:1200]), "X[:5000]": voc(X)}
cov["V7 kept pool (1,051)"] = {w for r in jl(f"{A}/man/x1200_v7.jsonl") for w in W(r.get("transcript") or r.get("raw_sentence") or "")}
raw = set()
for f in glob.glob(f"{SV}/a22/x/raw/sbcsae/TRN/*.trn"):
    raw |= set(W(re.sub(r"\(\([^)]*\)\)|\([A-Za-z]+\)|<[A-Z@%]+|[A-Z@%]+>|@+\w*|[\[\]\d=%~]", " ", open(f, encoding="latin-1").read())))
for dlg in json.load(open(f"{SV}/a22/x/raw/taskmaster1/woz-dialogs.json")):
    for u in dlg["utterances"]: raw |= set(W(u["text"]))
cov["all SBCSAE + TM1 words"] = raw

out = {"days": {}, "coverage": {}, "U_tokens": len(utok), "U_types": len({w for w, _ in utok}), "U_errors": sum(e for _, e in utok)}
print(f"{'day':6s} clips words  err  WER   U-share  U-err-rate  seen-err-rate  N-err ins")
for d in sorted(day):
    c = day[d]; r = lambda a, b: c[a] / c[b] if c[b] else 0
    out["days"][d] = dict(c)
    print(f"{d:6s} {c['clips']:5d} {c['words']:5d} {c['err']:4d} {r('err','words'):.3f}  {r('U_words','words'):.3f}    "
          f"{c['U_err']:2d}/{c['U_words']:3d} {r('U_err','U_words'):.2f}   {c['S_err']:2d}/{c['S_words']:4d} {r('S_err','S_words'):.3f}   "
          f"{c['N_err']:2d}  {c['ins']:2d}")
print(f"\nin-home U (unseen in T training text): {out['U_tokens']} tokens, {out['U_types']} types, {out['U_errors']} chain errors")
for name, V in cov.items():
    hit = [(w, e) for w, e in utok if w in V]
    out["coverage"][name] = dict(vocab=len(V), U_tokens=len(hit), U_types=len({w for w, _ in hit}), U_errors=sum(e for _, e in hit))
    print(f"  {name:24s} vocab {len(V):6d}: covers {len(hit):3d}/{len(utok)} U tokens, "
          f"{len({w for w, _ in hit}):3d}/{out['U_types']} types, {sum(e for _, e in hit):2d}/{out['U_errors']} U errors")
Path(f"{SV}/a22/e/vocab_check.json").write_text(json.dumps(out, indent=1) + "\n")

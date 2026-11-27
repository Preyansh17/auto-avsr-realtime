"""PLAN 7.21 add-on: word-level split of the HW2 home-data gain (0 GPU, read-only on Tianyu's predictions).

Each in-home reference word (fold k) gets one class:
  N  number / percent word
  H  in the fold's home_train text only (not in any non-home training role)
  C  in non-home training text (s3_train, s3ov_train, real_all, v34_train of fold k)
  U  in no training text of fold k
Errors: Levenshtein alignment of normalized ref vs hyp; substitutions and deletions are charged to the ref word's class,
insertions to their own bucket "I". Paired clip bootstrap (10k) of arm B - arm A per class.
Primary: seed 1 (all 5 folds present for every HW2 arm). Secondary: seeds 1+7 on clips present in all four runs.
"""
import json, os, re, sys
from collections import Counter
import numpy as np

H = "/scratch/th3482/Dysarthric_ASR/runs/s3v34/home_eval_v1/bp"
P = "/scratch/th3482/Dysarthric_ASR/data/patients/splits/semg3_rcv_20261109_v1/roles"
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
W = lambda t: re.sub(r"[^a-z' ]", " ", t.lower()).split()
NUM = set("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
          "eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand percent".split())
CL = "NHCU"

fold, nonhome, home = {}, {}, {}
for k in range(5):
    nonhome[k] = {w for role in ("s3_train", "s3ov_train", "real_all", "v34_train")
                  for r in jl(f"{P}/rcv{k}_{role}.jsonl") for w in W(r["transcript"])}
    home[k] = {w for r in jl(f"{P}/rcv{k}_home_train.jsonl") for w in W(r["transcript"])}
    for r in jl(f"{P}/rcv{k}_home_val.jsonl"):
        fold[r["rel_path"]] = k


def wcls(w, k):
    return "N" if w in NUM else "C" if w in nonhome[k] else "H" if w in home[k] else "U"


def align(ref, hyp):
    """Return per-ref-word error flags (sub/del) and insertion count, from a minimum-edit alignment."""
    n, m = len(ref), len(hyp)
    D = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1): D[i][0] = i
    for j in range(m + 1): D[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i][j] = min(D[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]), D[i - 1][j] + 1, D[i][j - 1] + 1)
    err, ins, i, j = [0] * n, 0, n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i][j] == D[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            err[i - 1] = int(ref[i - 1] != hyp[j - 1]); i, j = i - 1, j - 1
        elif i > 0 and D[i][j] == D[i - 1][j] + 1:
            err[i - 1] = 1; i -= 1
        else:
            ins += 1; j -= 1
    return err, ins, D[n][m]


def load(arm, s, a):
    out, mism = {}, 0
    for k in range(5):
        p = f"{H}/{arm}/f{k}/seed{s}/a{a}/evaluation/rcv{k}_home_val.predictions.json"
        if not os.path.exists(p): continue
        for r in json.load(open(p)):
            ref, hyp = r["normalized_ground_truth"].split(), r["normalized_prediction"].split()
            err, ins, ed = align(ref, hyp)
            mism += ed != r["edit_distance"]
            c = Counter({x: 0 for x in CL + "I"})
            for w, e in zip(ref, err): c[wcls(w, fold[r["rel_path"]])] += e
            c["I"] += ins
            out[r["rel_path"]] = c
    if mism: print(f"  WARNING {arm} s{s} a{a}: {mism} clips where alignment != reported edit_distance", file=sys.stderr)
    return out


# reference word counts per class (all 193 clips)
refc = Counter()
for k in range(5):
    for r in json.load(open(f"{H}/hw2/rc0/f{k}/seed1/a0.75/evaluation/rcv{k}_home_val.predictions.json")):
        for w in r["normalized_ground_truth"].split(): refc[wcls(w, k)] += 1
print("reference words per class (193 clips):", {c: refc[c] for c in CL}, "total", sum(refc.values()))

rng = np.random.default_rng(0)
PAIRS = [("hw2/rc0", "hw2/rh4"), ("hw2/rc0sp", "hw2/rh4sp")]
for a in ("0.75", "1.0"):
    for label, seeds in (("seed 1, 193 clips", (1,)), ("seeds 1+7, clips in all runs", (1, 7))):
        runs = {(arm, s): load(arm, s, a) for A, B in PAIRS for arm in (A, B) for s in seeds}
        print(f"\n## WiSE {a}, {label}")
        for A, B in PAIRS:
            keys = sorted(set.intersection(*[set(runs[(x, s)]) for x in (A, B) for s in seeds]))
            row = []
            for c in CL + "I" + "T":
                f = (lambda cc: sum(cc.values())) if c == "T" else (lambda cc: cc[c])
                ea = np.array([sum(f(runs[(A, s)][x]) for s in seeds) for x in keys])
                eb = np.array([sum(f(runs[(B, s)][x]) for s in seeds) for x in keys])
                d = eb - ea
                bs = np.sort(d[rng.integers(0, len(d), (10000, len(d)))].sum(1))
                row.append(f"{c} {ea.sum()}->{eb.sum()} {d.sum():+d} [{bs[250]:+d},{bs[9750]:+d}]")
            print(f"  {B.split('/')[1]} - {A.split('/')[1]} (n={len(keys)}): " + " | ".join(row))

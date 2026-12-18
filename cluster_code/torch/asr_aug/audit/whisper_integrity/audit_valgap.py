"""Why is val WER of augmented arms much lower than R while test is not? Per-sentence val/test errors vs nearest synthetic sentence."""
import csv
import os
import sys

import sentencepiece as spm

sys.path.insert(0, "/home/pa2753/auto-avsr-realtime")
from asr_baselines.metrics import normalize  # noqa: E402

BASE = "/scratch/pa2753/asr_aug"
sp = spm.SentencePieceProcessor(model_file="/home/pa2753/auto-avsr-realtime/spm/spm_unigram_1023.model")


def ed(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def texts(p):
    out = []
    for l in open(p).read().splitlines():
        if l.strip():
            q = l.split(",")
            out.append(normalize(sp.decode([int(t) for t in q[3].split()])))
    return out


syn = sorted(set(texts(f"{BASE}/data/synth_kept_A.csv") + texts(f"{BASE}/data/synth_kept_B.csv")))
real_train = set(texts("/scratch/pa2753/avsr_realtime/labels/splitv1/merged/train_spm1023.csv"))


def load(p):
    with open(p) as f:
        return {os.path.basename(r["path"]): (normalize(r["ref"]).split(), normalize(r["hyp"]).split())
                for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)}


for split in ("val", "test"):
    arms = {a: [load(f"{BASE}/runs/whisper_{a}_seed{s}/{split}_hyps.tsv") for s in (1, 2, 3)] for a in ("R", "M0.5", "A0.5", "D0.5")}
    keys = sorted(arms["R"][0])
    tot = {a: 0 for a in arms}
    nw = 0
    near_hist = {}
    rows = []
    for k in keys:
        ref = arms["R"][0][k][0]
        nw += len(ref)
        e = {a: sum(ed(ref, run[k][1]) for run in arms[a]) for a in arms}
        for a in arms:
            tot[a] += e[a]
        d = min(ed(ref, s.split()) for s in syn)
        intrain = " ".join(ref) in real_train
        near_hist[d] = near_hist.get(d, 0) + 1
        rows.append((e["R"] - e["A0.5"], d, intrain, " ".join(ref), e))
    print(f"== {split}: words={nw}; total errors over 3 seeds:", tot, "; WER%:", {a: round(100 * v / (3 * nw), 2) for a, v in tot.items()})
    print("   nearest-synthetic word edit distance histogram:", dict(sorted(near_hist.items())))
    print("   ref sentences exactly in real train:", sum(r[2] for r in rows), "/", len(rows))
    for r in sorted(rows, reverse=True)[:8]:
        print(f"   R-A0.5={r[0]:+d} nearest_syn_ed={r[1]} in_train={r[2]} errs={r[4]} | {r[3]}")

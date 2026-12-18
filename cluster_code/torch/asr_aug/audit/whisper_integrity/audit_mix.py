"""Audit train.csv composition of whisper arms (seeds 1-3). Read-only except writing regenerated CSVs to OUTD."""
import collections
import filecmp
import itertools
import os
import subprocess
import sys

BASE = "/scratch/pa2753/asr_aug"
DATA = f"{BASE}/data"
REAL = "/scratch/pa2753/avsr_realtime/labels/splitv1/merged/train_spm1023.csv"
OUTD = f"{BASE}/audit/whisper_integrity/regen"
PY = "/scratch/pa2753/envs/whisper_asr/bin/python"
os.makedirs(OUTD, exist_ok=True)


def rows(p):
    return [l for l in open(p).read().splitlines() if l.strip()]


real = rows(REAL)
realset = set(real)
src = {k: rows(f"{DATA}/{k}.csv") for k in ["synth_kept_A", "synth_kept_B", "synth_durkept_A", "synth_durkept_B"]}
srcset = {k: set(v) for k, v in src.items()}
print("source sizes", {k: (len(v), len(srcset[k])) for k, v in src.items()}, "real", len(real), len(realset))
# kept subset of durkept?
print("kept_A subset of durkept_A:", srcset["synth_kept_A"] <= srcset["synth_durkept_A"],
      "kept_B subset of durkept_B:", srcset["synth_kept_B"] <= srcset["synth_durkept_B"])
print("A/B overlap kept:", len(srcset["synth_kept_A"] & srcset["synth_kept_B"]))

ARMS = ["R", "S", "M0.5", "M1", "M2", "M4", "A0.5", "B0.5", "D0.5"]
synth_by = collections.defaultdict(dict)
for arm in ARMS:
    for s in (1, 2, 3):
        d = f"{BASE}/runs/whisper_{arm}_seed{s}"
        p = f"{d}/train.csv"
        tag = f"{arm} s{s}"
        if not os.path.exists(p):
            print(f"{tag}: NO train.csv (files: {sorted(os.listdir(d))})")
            continue
        r = rows(p)
        stem = "synth_durkept" if arm[0] == "D" else "synth_kept"
        A, B = srcset[f"{stem}_A"], srcset[f"{stem}_B"]
        n_real = sum(x in realset for x in r)
        n_a = sum(x in A for x in r)
        n_b = sum(x in B for x in r)
        other = [x for x in r if x not in realset and x not in A and x not in B]
        # also check against the other stem (wrong-pool draws)
        ostem = "synth_kept" if stem == "synth_durkept" else "synth_durkept"
        dup = len(r) - len(set(r))
        n_tot = len(r)
        if arm == "R":
            exp_real, exp_syn = 314, 0
        elif arm == "S":
            exp_real, exp_syn = 0, len(src["synth_kept_A"]) + len(src["synth_kept_B"])
        else:
            exp_real, exp_syn = 314, round(float(arm[1:]) * 314)
        if arm[0] in "MD":
            exp_a, exp_b = exp_syn // 2, exp_syn - exp_syn // 2
        elif arm[0] == "A":
            exp_a, exp_b = exp_syn, 0
        elif arm[0] == "B":
            exp_a, exp_b = 0, exp_syn
        elif arm == "S":
            exp_a, exp_b = len(src["synth_kept_A"]), len(src["synth_kept_B"])
        else:
            exp_a, exp_b = 0, 0
        ok = (n_real == exp_real and n_a == exp_a and n_b == exp_b and not other and dup == 0 and n_tot == exp_real + exp_syn)
        realorder = "real-order-identical" if r == real else ""
        print(f"{tag}: rows={n_tot} real={n_real}/{exp_real} A={n_a}/{exp_a} B={n_b}/{exp_b} other={len(other)} dup={dup} "
              f"{'OK' if ok else 'MISMATCH'} {realorder}")
        if other:
            print("   other sample:", other[:2])
        synth_by[arm][s] = frozenset(x for x in r if x not in realset)
        # regenerate with current make_mix.py and compare byte-for-byte
        out = f"{OUTD}/whisper_{arm}_seed{s}.csv"
        subprocess.run([PY, f"{BASE}/code/make_mix.py", "--arm", arm, "--seed", str(s), "--out", out],
                       check=True, capture_output=True)
        same = filecmp.cmp(out, p, shallow=False)
        same_set = set(rows(out)) == set(r)
        print(f"   regen with current make_mix.py: byte-identical={same} same-row-set={same_set}")

for arm, d in synth_by.items():
    if arm in ("R", "S"):
        continue
    for a, b in itertools.combinations(sorted(d), 2):
        inter = len(d[a] & d[b])
        print(f"{arm}: seed{a} vs seed{b} synthetic overlap {inter}/{len(d[a])} identical={d[a] == d[b]}")
# S identical across seeds? (expected same set, different order)
if "S" in synth_by:
    print("S sets identical across seeds:", len({v for v in synth_by["S"].values()}) == 1)

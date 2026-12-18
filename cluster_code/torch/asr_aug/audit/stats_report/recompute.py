"""Independent recompute of asr_aug/report.py numbers (audit, read-only). Run with python -B."""
import csv, glob, os, re, string, sys, json, collections, statistics
import numpy as np

BASE = "/scratch/pa2753/asr_aug"
OUT = os.path.dirname(os.path.abspath(__file__))

# --- independent normaliser: lower, every ASCII punctuation char -> space, whitespace split
PUN = set(string.punctuation)
def my_norm(t):
    return "".join(" " if c in PUN else c for c in t.lower()).split()

# --- independent Levenshtein with backtrace (prefer diagonal, then del, then ins)
def my_align(r, h):
    n, m = len(r), len(h)
    D = np.zeros((n + 1, m + 1), dtype=int)
    D[:, 0] = np.arange(n + 1); D[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i-1, j-1] + (r[i-1] != h[j-1]), D[i-1, j] + 1, D[i, j-1] + 1)
    i, j, S, Dl, I = n, m, 0, 0, 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i, j] == D[i-1, j-1] + (r[i-1] != h[j-1]):
            S += r[i-1] != h[j-1]; i -= 1; j -= 1
        elif i > 0 and D[i, j] == D[i-1, j] + 1:
            Dl += 1; i -= 1
        else:
            I += 1; j -= 1
    assert S + Dl + I == D[n, m]
    return S, Dl, I

sys.path.insert(0, "/home/pa2753/auto-avsr-realtime")
sys.path.insert(0, f"{BASE}/code")
import report  # noqa  (read-only import; run with -B so no pyc is written)
from asr_baselines.metrics import normalize, compute_wer_cer
import jiwer

def read(tsv):
    rows = list(csv.DictReader(open(tsv), delimiter="\t"))
    return rows

runs = {}
for d in sorted(glob.glob(f"{BASE}/runs/*_seed[123]")):
    m = re.match(r"(whisper|nemotron)_(.+)_seed(\d+)$", os.path.basename(d))
    for split in ("test", "val"):
        f = f"{d}/{split}_hyps.tsv"
        if os.path.exists(f):
            runs[(m.group(1), m.group(2), int(m.group(3)), split)] = read(f)

# ---- (a) alignment comparisons
mism_tot = mism_sdi_rep = mism_sdi_jiwer_mine = mism_norm = 0
n_utt = 0
sdi_tot = collections.Counter()
examples = []
per = {}
for key, rows in runs.items():
    for r in rows:
        ref, hyp = my_norm(r["ref"]), my_norm(r["hyp"])
        if ref != normalize(r["ref"]).split() or hyp != normalize(r["hyp"]).split():
            mism_norm += 1
        mine = my_align(ref, hyp)
        rep = report.align(ref, hyp)
        o = jiwer.process_words(" ".join(ref) if ref else "", " ".join(hyp) if hyp else "") if ref else None
        jw = (o.substitutions, o.deletions, o.insertions) if o else (0, 0, len(hyp))
        n_utt += 1
        if not (sum(mine) == sum(rep) == sum(jw)):
            mism_tot += 1
        if rep != mine:
            mism_sdi_rep += 1
            if len(examples) < 6:
                examples.append((key, " ".join(ref), " ".join(hyp), "mine", mine, "report", rep, "jiwer", jw))
        if jw != mine:
            mism_sdi_jiwer_mine += 1
        for nm, v in (("mine", mine), ("report", rep), ("jiwer", jw)):
            sdi_tot[(key[0], key[1], key[3], nm, "S")] += v[0]
            sdi_tot[(key[0], key[1], key[3], nm, "D")] += v[1]
            sdi_tot[(key[0], key[1], key[3], nm, "I")] += v[2]
        per[(key, os.path.basename(r["path"]))] = dict(ref=ref, hyp=hyp, err=sum(mine), n=len(ref), S=mine[0], D=mine[1], I=mine[2], rawref=r["ref"], rawhyp=r["hyp"])
print(f"(a) utterances checked={n_utt}; total-error mismatches (mine/report/jiwer)={mism_tot}; "
      f"S/D/I split report!=mine: {mism_sdi_rep}; jiwer!=mine: {mism_sdi_jiwer_mine}; normaliser mismatches: {mism_norm}")
for e in examples:
    print("   SDI-diff", e)
# S/D/I arm totals (test) by method
for model in ("whisper", "nemotron"):
    arms = sorted({k[1] for k in runs if k[0] == model})
    for arm in arms:
        s = []
        for nm in ("mine", "report", "jiwer"):
            s.append(nm + ":" + "/".join(f"{sdi_tot[(model, arm, 'test', nm, x)]/3:.1f}" for x in "SDI"))
        print(f"   SDI mean/seed {model} {arm} test  " + "  ".join(s))

# ---- (b) corpus WER per run vs jiwer list WER vs log lines
logw = {}
for f in glob.glob(f"{BASE}/logs/aug_w_*_s[123]_*.out") + glob.glob(f"{BASE}/logs/aug_n_*_s[123]_*.out") + [f"{BASE}/logs/aug_judge_19616213.out"]:
    lines = open(f, errors="replace").read().splitlines()
    last = None
    for ln in lines:
        mm = re.search(r"N=(\d+)\s+WER=([\d.]+)", ln)
        if mm:
            last = (int(mm.group(1)), float(mm.group(2)))
        mw = re.search(r"wrote (\S+/runs/(whisper|nemotron)_(\S+)_seed(\d+)/(test|val)_hyps\.tsv)", ln)
        if mw and last:
            logw[(mw.group(2), mw.group(3), int(mw.group(4)), mw.group(5))] = last
print("\n(b) corpus WER (sum err / sum ref words) vs compute_wer_cer(jiwer) vs log line")
bad = 0
for key, rows in sorted(runs.items()):
    e = sum(per[(key, os.path.basename(r['path']))]["err"] for r in rows)
    n = sum(per[(key, os.path.basename(r['path']))]["n"] for r in rows)
    cw = compute_wer_cer([r["ref"] for r in rows], [r["hyp"] for r in rows])["wer"]
    lg = logw.get(key)
    ok = abs(e / n - cw) < 1e-12 and (lg is None or (lg[0] == len(rows) and abs(round(e / n, 4) - lg[1]) < 1e-9))
    bad += not ok
    print(f"   {key}: err={e} n={n} mine={e/n:.4f} jiwer={cw:.4f} log={lg} {'OK' if ok else 'MISMATCH'}")
print(f"   mismatches: {bad}")

# ---- refs identical across runs; basenames unique
print("\n(c0) ref/basename consistency")
for model in ("whisper", "nemotron"):
    for split in ("test", "val"):
        keys = [k for k in runs if k[0] == model and k[3] == split]
        if not keys:
            continue
        base = {os.path.basename(r["path"]): r["ref"] for r in runs[keys[0]]}
        print(f"   {model} {split}: rows={len(runs[keys[0]])} unique basenames={len(base)} unique ref texts={len(set(base.values()))}")
        for k in keys:
            b2 = {os.path.basename(r["path"]): r["ref"] for r in runs[k]}
            if b2 != base:
                print("   REF/KEY MISMATCH", k, len(set(b2) ^ set(base)))
json.dump({"|".join(map(str, k[0])) + "|" + k[1]: v for k, v in per.items()}, open(f"{OUT}/per_utt.json", "w"))

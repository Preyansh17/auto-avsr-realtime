"""Independent recomputation of report.py numbers (read-only on existing files)."""
import collections, csv, glob, json, os, re, sys, string
import numpy as np
import jiwer
import sentencepiece as spm

BASE = "/scratch/pa2753/asr_aug"
sys.path.insert(0, f"{BASE}/code")
sys.path.insert(0, "/home/pa2753/auto-avsr-realtime")
import report  # noqa  (only defines functions at import)
from asr_baselines.metrics import compute_wer_cer, normalize as repo_norm

_P = re.compile(f"[{re.escape(string.punctuation)}]")
def norm(t):
    return " ".join(_P.sub(" ", t.lower()).split())

def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]

ARMS = {"whisper": ["R", "S", "M0.5", "M1", "M2", "M4", "A0.5", "B0.5", "D0.5"], "nemotron": ["R", "S", "M0.5"]}
data = {}
mism_tot = mism_sdi = 0
nrows = 0
for model, arms in ARMS.items():
    for arm in arms:
        for s in (1, 2, 3):
            d = f"{BASE}/runs/{model}_{arm}_seed{s}"
            rows = list(csv.DictReader(open(f"{d}/test_hyps.tsv"), delimiter="\t"))
            out = {}
            raw_refs, raw_hyps = [], []
            for r in rows:
                b = os.path.basename(r["path"])
                assert b not in out, ("dup basename", d, b)
                ref, hyp = norm(r["ref"]).split(), norm(r["hyp"]).split()
                assert norm(r["ref"]) == repo_norm(r["ref"]) and norm(r["hyp"]) == repo_norm(r["hyp"])
                s_, d_, i_ = report.align(ref, hyp)
                e_lev = lev(ref, hyp)
                if ref:
                    o = jiwer.process_words(" ".join(ref), " ".join(hyp) if hyp else "")
                    js, jd, ji = o.substitutions, o.deletions, o.insertions
                else:
                    js = jd = 0; ji = len(hyp)
                nrows += 1
                if not (s_ + d_ + i_ == e_lev == js + jd + ji):
                    mism_tot += 1; print("TOTAL MISMATCH", d, b, ref, hyp, (s_, d_, i_), e_lev, (js, jd, ji))
                if (s_, d_, i_) != (js, jd, ji):
                    mism_sdi += 1
                    print("SDI differs (total equal)", model, arm, s, " ".join(ref), "|", " ".join(hyp), (s_, d_, i_), (js, jd, ji))
                out[b] = dict(ref=ref, hyp=hyp, err=s_ + d_ + i_, n=len(ref), sub=s_, dele=d_, ins=i_, rawref=r["ref"], path=r["path"])
                raw_refs.append(r["ref"]); raw_hyps.append(r["hyp"])
            cw = compute_wer_cer(raw_refs, raw_hyps)
            data[(model, arm, s)] = out
            tot_e = sum(v["err"] for v in out.values()); tot_n = sum(v["n"] for v in out.values())
            print(f"{model:8s} {arm:5s} s{s} N={len(out)} words={tot_n} err={tot_e} WER={100*tot_e/tot_n:.4f}  compute_wer_cer={100*cw['wer']:.4f} n_words={cw['n_words']}")
print(f"rows checked {nrows}; total-error mismatches {mism_tot}; S/D/I split differences {mism_sdi}")

# ref + key consistency across runs
for model in ARMS:
    keys = None; refs = None
    for k, v in data.items():
        if k[0] != model: continue
        if keys is None:
            keys = set(v); refs = {u: v[u]["ref"] for u in v}; k0 = k
        assert set(v) == keys, ("key set differs", k, k0)
        diff = [u for u in v if v[u]["ref"] != refs[u]]
        if diff: print("REF DIFF", k, "vs", k0, diff[:3])
        rawdiff = [u for u in v if v[u]["rawref"] != data[k0][u]["rawref"]]
        if rawdiff: print("RAW REF DIFF", k, len(rawdiff))
    print(model, "keys/ref consistent across", sum(1 for k in data if k[0] == model), "runs; n utts", len(keys))
# whisper vs nemotron refs (keys differ in extension)
w = {os.path.splitext(u)[0]: v["ref"] for u, v in data[("whisper", "R", 1)].items()}
n = {os.path.splitext(u)[0]: v["ref"] for u, v in data[("nemotron", "R", 1)].items()}
print("whisper vs nemotron test keys equal:", set(w) == set(n), "refs equal:", all(w[u] == n[u] for u in w if u in n))
# nemotron R path roots vs aug roots
print("nemotron R path example:", next(iter(data[("nemotron", "R", 1)].values()))["path"])
print("nemotron M0.5 path example:", next(iter(data[("nemotron", "M0.5", 1)].values()))["path"])

# SPM-decoded labels
sp = spm.SentencePieceProcessor(model_file="/home/pa2753/auto-avsr-realtime/spm/spm_unigram_1023.model")
L = "/scratch/pa2753/avsr_realtime/labels/splitv1/merged"
lab = {}
for split in ("train", "val", "test"):
    lab[split] = []
    for r in csv.reader(open(f"{L}/{split}_spm1023.csv")):
        txt = sp.decode([int(t) for t in r[3].split()])
        lab[split].append((r[0], r[1], norm(txt)))
vocab = {sp_: set(w for _, _, t in lab[sp_] for w in t.split()) for sp_ in lab}
forb = (vocab["val"] | vocab["test"]) - vocab["train"]
print("train vocab", len(vocab["train"]), "val vocab", len(vocab["val"]), "test vocab", len(vocab["test"]))
print("words in val|test not in train:", sorted(forb))
print("  val-only of those:", sorted((vocab["val"] - vocab["test"]) & forb), " test-only:", sorted((vocab["test"] - vocab["val"]) & forb))
aud = set(json.load(open(f"{BASE}/data/audit.json"))["forbidden_words"])
print("audit.json forbidden:", sorted(aud), "equal to recomputed:", aud == forb)
# test refs from labels vs hyps refs
lt = {os.path.splitext(os.path.basename(p))[0]: t for _, p, t in lab["test"]}
print("label-decoded test refs == whisper tsv refs:", all(lt[u] == " ".join(w[u]) for u in w), len(lt))
unseen = [u for u in w if aud & set(w[u])]
print("unseen-word test sentences:")
for u in unseen: print("   ", " ".join(w[u]), "->", sorted(aud & set(w[u])))
# sentences repeated?
tt = collections.Counter(" ".join(v) for v in w.values())
print("test: distinct sentence texts", len(tt), "of", len(w), "; repeated:", {k: c for k, c in tt.items() if c > 1})
vt = collections.Counter(t for _, _, t in lab["val"])
print("val: distinct", len(vt), "of", len(lab["val"]))
trt = set(t for _, _, t in lab["train"])
print("test sentences whose exact text is in train:", sum(1 for t in tt if t in trt), "; val:", sum(1 for t in vt if t in trt), "; val∩test texts:", len(set(tt) & set(vt)))
# 'but' handling
print("val sentences with 'but':", [t for _, _, t in lab["val"] if "but" in t.split()])
print("test sentences with any word not in train:", [(t, sorted(set(t.split()) - vocab["train"])) for t in tt if set(t.split()) - vocab["train"]])
# synthetic training CSVs containing forbidden words
for stem in ("synth_kept_A", "synth_kept_B", "synth_durkept_A", "synth_durkept_B"):
    hits = 0; nn = 0
    for r in csv.reader(open(f"{BASE}/data/{stem}.csv")):
        txt = norm(sp.decode([int(t) for t in r[3].split()])); nn += 1
        if aud & set(txt.split()): hits += 1
    print(stem, nn, "rows; rows containing a forbidden word:", hits)

import pickle
pickle.dump({k: {u: {kk: vv for kk, vv in v.items() if kk in ("ref", "hyp", "err", "n", "sub", "dele", "ins")} for u, v in d.items()} for k, d in data.items()},
            open(f"{BASE}/audit/stats/test_rows.pkl", "wb"))
# val (whisper only)
val = {}
for arm in ARMS["whisper"]:
    for s in (1, 2, 3):
        p = f"{BASE}/runs/whisper_{arm}_seed{s}/val_hyps.tsv"
        rows = list(csv.DictReader(open(p), delimiter="\t"))
        e = sum(lev(norm(r["ref"]).split(), norm(r["hyp"]).split()) for r in rows); nn = sum(len(norm(r["ref"]).split()) for r in rows)
        val[(arm, s)] = 100 * e / nn
for arm in ARMS["whisper"]:
    v = [val[(arm, s)] for s in (1, 2, 3)]
    print(f"val {arm:5s}", " ".join(f"{x:.2f}" for x in v), f"mean {np.mean(v):.2f}")

import csv, glob, os, re, sys, string, collections, json
import numpy as np
import jiwer
import sentencepiece as spm

B = "/scratch/pa2753/asr_aug"
sys.path.insert(0, f"{B}/code")
sys.path.insert(0, "/home/pa2753/auto-avsr-realtime")
import report  # only to compare its align()
from asr_baselines.metrics import normalize as mnorm, compute_wer_cer

PUN = set(string.punctuation)
def mynorm(t):
    t = t.lower()
    t = "".join(" " if c in PUN else c for c in t)
    return t.split()

def lev(r, h):
    n, m = len(r), len(h)
    D = np.zeros((n + 1, m + 1), int)
    D[:, 0] = range(n + 1); D[0, :] = range(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i-1, j] + 1, D[i, j-1] + 1, D[i-1, j-1] + (r[i-1] != h[j-1]))
    return D[n, m]

def read_raw(p):
    lines = open(p, encoding="utf-8").read().split("\n")
    assert lines[0] == "path\tref\thyp", lines[0]
    out = []
    for ln in lines[1:]:
        if not ln: continue
        f = ln.split("\t")
        assert len(f) == 3, (p, ln)
        out.append(f)
    return out

def read_dict(p):
    return [(r["path"], r["ref"], r["hyp"]) for r in csv.DictReader(open(p), delimiter="\t")]

arms_w = ["R", "S", "M0.5", "M1", "M2", "M4", "A0.5", "B0.5", "D0.5"]
arms_n = ["R", "S", "M0.5"]
data = {}
nonascii = collections.Counter()
mismatch_parse = 0
for model, arms in (("whisper", arms_w), ("nemotron", arms_n)):
    for a in arms:
        for s in (1, 2, 3):
            p = f"{B}/runs/{model}_{a}_seed{s}/test_hyps.tsv"
            raw = read_raw(p); dic = read_dict(p)
            if [tuple(x) for x in raw] != dic: mismatch_parse += 1; print("PARSE MISMATCH", p)
            rows = {}
            for path, ref, hyp in raw:
                for ch in ref + hyp:
                    if ord(ch) > 127: nonascii[(model, ch)] += 1
                b = os.path.basename(path)
                assert b not in rows, ("dup basename", p, b)
                rows[b] = (path, ref, hyp)
            data[(model, a, s)] = rows
print("parse mismatches", mismatch_parse, "nonascii", dict(nonascii))

# (a) alignment comparison
tot = collections.Counter()
diff_sdi = 0; diff_err = 0; n_utt = 0
for k, rows in data.items():
    refs = [mynorm(r) for _, r, _ in rows.values()]
    hyps = [mynorm(h) for _, _, h in rows.values()]
    for (path, r, h), rw, hw in zip(rows.values(), refs, hyps):
        assert rw == mnorm(r).split() and hw == mnorm(h).split()
        s, d, i = report.align(rw, hw)
        e = lev(rw, hw)
        if len(rw) and len(hw):
            o = jiwer.process_words(" ".join(rw), " ".join(hw))
            js, jd, ji = o.substitutions, o.deletions, o.insertions
        else:
            js, jd, ji = 0, len(rw), len(hw)
        n_utt += 1
        if s + d + i != e or e != js + jd + ji: diff_err += 1; print("ERRDIFF", k, path, s, d, i, e, js, jd, ji)
        if (s, d, i) != (js, jd, ji): diff_sdi += 1; print("SDI split differs", k[0], k[1], k[2], os.path.basename(path)[:40], (s, d, i), (js, jd, ji))
print(f"utts {n_utt}; total-error mismatches {diff_err}; S/D/I split differences vs jiwer {diff_sdi}")

# (b) corpus WER vs logs
def logwer(model, a, s):
    if model == "whisper" and a == "R":
        L = open(f"{B}/logs/aug_judge_19616213.out").read().split("\n")
        for j, ln in enumerate(L):
            if ln.startswith("wrote") and f"whisper_R_seed{s}/test_hyps.tsv" in ln:
                return float(re.search(r"WER=([\d.]+)", L[j-1]).group(1))
    fs = glob.glob(f"{B}/logs/aug_w_{a}_s{s}_*.out")
    if model != "whisper" or len(fs) != 1: return None
    L = open(fs[0]).read().split("\n")
    for j, ln in enumerate(L):
        if ln.startswith("wrote") and ln.endswith("test_hyps.tsv"):
            return float(re.search(r"WER=([\d.]+)", L[j-1]).group(1))

my = {}
for k, rows in data.items():
    E = sum(lev(mynorm(r), mynorm(h)) for _, r, h in rows.values()); N = sum(len(mynorm(r)) for _, r, _ in rows.values())
    cw = compute_wer_cer([r for _, r, _ in rows.values()], [h for _, _, h in rows.values()])["wer"]
    lw = logwer(*k)
    my[k] = E / N
    flag = "" if (lw is None or abs(round(E / N, 4) - lw) < 1e-9) else "  <-- LOG MISMATCH"
    print(f"{k[0]:8s} {k[1]:5s} s{k[2]} E={E:3d} N={N} wer={100*E/N:.3f} compute_wer_cer={100*cw:.3f} log={lw}{flag}")

# refs identical across runs within model
for model, arms in (("whisper", arms_w), ("nemotron", arms_n)):
    keys = [k for k in data if k[0] == model]
    base = {re.sub(r"\.(mp4|wav)$", "", b): mynorm(v[1]) for b, v in data[keys[0]].items()}
    for k in keys:
        cur = {re.sub(r"\.(mp4|wav)$", "", b): mynorm(v[1]) for b, v in data[k].items()}
        assert cur == base, ("ref mismatch", k)
    print(model, "refs identical across", len(keys), "runs; n words", sum(map(len, base.values())))
wb = {re.sub(r"\.(mp4|wav)$", "", b): mynorm(v[1]) for b, v in data[("whisper", "R", 1)].items()}
nb = {re.sub(r"\.(mp4|wav)$", "", b): mynorm(v[1]) for b, v in data[("nemotron", "R", 1)].items()}
print("whisper vs nemotron refs identical:", wb == nb)

# (c) vocab
sp = spm.SentencePieceProcessor(model_file="/home/pa2753/auto-avsr-realtime/spm/spm_unigram_1023.model")
LB = "/scratch/pa2753/avsr_realtime/labels/splitv1/merged"
voc, sents = {}, {}
for sp_ in ("train", "val", "test"):
    rows = list(csv.reader(open(f"{LB}/{sp_}_spm1023.csv")))
    txt = [sp.decode([int(x) for x in r[3].split()]) for r in rows]
    sents[sp_] = [mynorm(t) for t in txt]
    voc[sp_] = {w for t in sents[sp_] for w in t}
    print(sp_, len(rows), "clips; vocab", len(voc[sp_]), "; any apostrophes:", any("'" in t for t in txt))
forb = (voc["val"] | voc["test"]) - voc["train"]
print("forbidden (val|test - train):", sorted(forb), " test-only:", sorted(voc["test"] - voc["train"]), " val-only:", sorted(voc["val"] - voc["train"]))
print("audit.json forbidden:", json.load(open(f"{B}/data/audit.json"))["forbidden_words"])
unseen = [" ".join(t) for t in sents["test"] if forb & set(t)]
print("unseen-word test sentences:", unseen)
print("'but' in test:", any("but" in t for t in sents["test"]), " in val:", sum("but" in t for t in sents["val"]))
# per-arm unseen hit of the specific word
json.dump({f"{k[0]}|{k[1]}|{k[2]}": {b: [mynorm(r), mynorm(h)] for b, (p, r, h) in v.items()} for k, v in data.items()},
          open("/scratch/pa2753/asr_aug/audit/stats/aligned.json", "w"))

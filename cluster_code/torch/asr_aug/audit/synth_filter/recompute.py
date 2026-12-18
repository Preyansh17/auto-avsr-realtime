"""Independent recompute of the synthetic filter (audit, read-only on inputs).
Writes only to /scratch/pa2753/asr_aug/audit/synth_filter/."""
import csv, json, os, sys, collections, statistics
import numpy as np
import soundfile as sf
import jiwer
import sentencepiece as spm

BASE = "/scratch/pa2753/asr_aug"
D = f"{BASE}/data"
ROOT = f"{BASE}/root"
OUT = f"{BASE}/audit/synth_filter"
LABELS = "/scratch/pa2753/avsr_realtime/labels/splitv1/merged"
sp = spm.SentencePieceProcessor(model_file="/home/pa2753/auto-avsr-realtime/spm/spm_unigram_1023.model")

import re, string
_P = re.compile(f"[{re.escape(string.punctuation)}]")
def norm(t): return " ".join(_P.sub(" ", t.lower()).split())

def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]

def scores(ref, hyp):
    ref, hyp = norm(ref), norm(hyp)
    o = jiwer.process_words(ref, hyp) if ref else None
    w = lev(ref.split(), hyp.split()) / max(1, len(ref.split()))
    c = lev(list(ref), list(hyp)) / max(1, len(ref))
    return {"wer": w, "ins_jiwer": o.insertions if o else 0, "cer": c, "hyp": hyp, "ref": ref}

def read_tsv(p):
    return list(csv.DictReader(open(p), delimiter="\t"))

# ---- (a) thresholds on real val
real = {r["path"]: scores(r["ref"], r["hyp"]) for r in read_tsv(f"{D}/judge_real_val.tsv")}
sys.path.insert(0, "/scratch/pa2753/asr_aug/code")
from filter_synth import wer_parts  # their insertion counter, for parity
for p, r in real.items():
    r["ins"] = wer_parts(r["ref"], r["hyp"])[1]
vals = {k: np.array([v[k] for v in real.values()]) for k in ("wer", "ins", "cer")}
print("n real val", len(real))
for k, a in vals.items():
    print(k, "pct95 linear", np.percentile(a, 95), "| higher", np.percentile(a, 95, method="higher"),
          "| lower", np.percentile(a, 95, method="lower"), "| sorted top6", sorted(a)[-6:])
print("ins counts", collections.Counter(vals["ins"].tolist()), "jiwer ins", collections.Counter(v["ins_jiwer"] for v in real.values()))
thr = {k: float(np.percentile(a, 95)) for k, a in vals.items()}
passA = np.mean([(v["wer"] <= thr["wer"] and v["ins"] <= thr["ins"]) for v in real.values()])
passB = np.mean([v["cer"] <= thr["cer"] for v in real.values()])
print("thr", thr, "real val pass A-rule", passA, "B-rule", passB)
print("real val corpus WER", jiwer.wer([v["ref"] for v in real.values()], [v["hyp"] for v in real.values()]))
# bootstrap CI of the thresholds (n=40)
rng = np.random.default_rng(0)
for k, a in vals.items():
    bs = [np.percentile(rng.choice(a, len(a)), 95) for _ in range(5000)]
    print(k, "bootstrap 95pct: 2.5/50/97.5 =", np.percentile(bs, [2.5, 50, 97.5]))

# same judge (R seed1 = judge) on TEST (never used for selection) + other seeds val/test for calibration spread
for s in (1, 2, 3):
    for split in ("val", "test"):
        p = f"{BASE}/runs/whisper_R_seed{s}/{split}_hyps.tsv"
        if not os.path.exists(p):
            continue
        rr = [scores(r["ref"], r["hyp"]) for r in read_tsv(p)]
        for r in rr: r["ins"] = wer_parts(r["ref"], r["hyp"])[1]
        w = np.array([r["wer"] for r in rr]); c = np.array([r["cer"] for r in rr]); i = np.array([r["ins"] for r in rr])
        pa = np.mean((w <= thr["wer"]) & (i <= thr["ins"])); pb = np.mean(c <= thr["cer"])
        print(f"R seed{s} {split}: n={len(rr)} p95 wer {np.percentile(w,95):.3f} ins {np.percentile(i,95):.2f} cer {np.percentile(c,95):.3f} "
              f"| pass under judge thr: A-rule {pa:.3f} B-rule {pb:.3f} | corpus WER {jiwer.wer([r['ref'] for r in rr],[r['hyp'] for r in rr]):.4f}")

# ---- (b) recompute keep/reject per clip
rate_recorded = json.load(open(f"{D}/real_rate.json"))["sec_per_word_median"]
rates, srs = [], collections.Counter()
for line in open(f"{LABELS}/train_spm1023.csv").read().splitlines():
    ds, rel, fr, tok = line.split(",")
    wav = os.path.splitext(f"{ROOT}/{ds}/{rel}")[0] + ".wav"
    inf = sf.info(wav); srs[inf.samplerate] += 1
    text = sp.decode([int(t) for t in tok.split()])
    rates.append(inf.frames / inf.samplerate / len(text.split()))
rate = statistics.median(rates)
print("real rate recomputed", rate, "recorded", rate_recorded, "n", len(rates), "real train sr", dict(srs))

info = json.load(open(f"{D}/synth_info.json"))
syn = {r["path"]: r for r in read_tsv(f"{D}/judge_synth.tsv")}
fc = {r["rel_path"]: r for r in csv.DictReader(open(f"{D}/filter_clips.csv"))}
allrows = {l.split(",")[1]: l for l in open(f"{D}/synth_all.csv").read().splitlines() if l.strip()}
pools = {e["norm"]: e for p in "AB" for e in json.load(open(f"{D}/pool_{p}.json"))}

def speech_fraction(wav, sr):
    n = int(0.025 * sr)
    if len(wav) < n: return 0.0
    fr = wav[: len(wav) // n * n].reshape(-1, n)
    db = 10 * np.log10(np.mean(fr ** 2, axis=1) + 1e-12)
    return float(np.mean((db > db.max() - 35) & (db > -60)))

mism = collections.Counter(); rows_out = []; durdiff = []; sr_c = collections.Counter(); sub_c = collections.Counter()
spm_bad = 0; ref_bad = 0
for i in info:
    rel = i["rel_path"]; path = f"{ROOT}/synth_higgs_b8/{rel}"
    inf = sf.info(path); sr_c[inf.samplerate] += 1; sub_c[(inf.channels, inf.subtype)] += 1
    wav, sr = sf.read(path, dtype="float32")
    wav = wav.mean(axis=1) if wav.ndim > 1 else wav
    true_dur = len(wav) / sr
    durdiff.append(abs(true_dur - i["duration"]))
    # tokens
    ds, rel2, fr, tok = allrows[rel].split(",")
    dec = sp.decode([int(t) for t in tok.split()])
    if dec != i["norm"] or i["norm"] not in pools or pools[i["norm"]]["pool"] != i["pool"]: spm_bad += 1
    if int(fr) != max(1, round(i["duration"] * 25)): mism["frames"] += 1
    j = syn[path]
    if norm(j["ref"]) != i["norm"]: ref_bad += 1
    s = scores(j["ref"], j["hyp"]); s["ins"] = wer_parts(s["ref"], s["hyp"])[1]
    nw = len(i["norm"].split()); ratio = true_dur / (nw * rate); sfr = speech_fraction(wav, sr)
    why = []
    if not (0.5 <= ratio <= 2.0) or true_dur > 15.0: why.append("dur")
    if sfr < 0.3: why.append("silent")
    bad = (s["wer"] > thr["wer"] or s["ins"] > thr["ins"]) if i["pool"] == "A" else s["cer"] > thr["cer"]
    if bad: why.append("judge")
    kept = not why; dkept = not ({"dur", "silent"} & set(why))
    f = fc[rel]
    if f["reject"] != "+".join(why): mism["reject"] += 1
    if (f["kept"] == "True") != kept: mism["kept"] += 1
    if (f["dur_kept"] == "True") != dkept: mism["dur_kept"] += 1
    if abs(float(f["judge_cer"]) - round(s["cer"], 3)) > 1e-3: mism["cer"] += 1
    if abs(float(f["judge_wer"]) - round(s["wer"], 3)) > 1e-3: mism["wer"] += 1
    if int(f["judge_ins"]) != s["ins"]: mism["ins"] += 1
    if abs(float(f["speech_frac"]) - round(sfr, 3)) > 1e-3: mism["sfrac"] += 1
    if abs(float(f["dur_ratio"]) - round(ratio, 3)) > 1e-3: mism["ratio"] += 1
    # extra quality metrics
    tw, hw = i["norm"].split(), s["hyp"].split()
    tset = collections.Counter(tw); hset = collections.Counter(hw)
    recall = sum((tset & hset).values()) / max(1, len(tw))
    rows_out.append({"rel_path": rel, "pool": i["pool"], "ref": i["ref"], "norm": i["norm"], "hyp": s["hyp"],
                     "wer": round(s["wer"], 3), "ins": s["ins"], "cer": round(s["cer"], 3), "recall": round(recall, 3),
                     "dur": round(true_dur, 3), "ratio": round(ratio, 3), "sfrac": round(sfr, 3),
                     "reject": "+".join(why), "kept": kept, "dur_kept": dkept, "n_words": nw})
print("clips", len(rows_out), "mismatches vs filter_clips.csv", dict(mism), "spm/pool bad", spm_bad, "judge-ref != norm", ref_bad)
print("synth sr", dict(sr_c), "channels/subtype", dict(sub_c), "max |meta dur - wav dur|", max(durdiff))
for p in "AB":
    cs = [r for r in rows_out if r["pool"] == p]
    print(p, "kept", sum(r["kept"] for r in cs), "durkept", sum(r["dur_kept"] for r in cs),
          collections.Counter(x for r in cs for x in r["reject"].split("+") if x))
# kept / durkept CSV content check
for flag, stem in (("kept", "synth_kept"), ("dur_kept", "synth_durkept")):
    for p in "AB":
        lines = [l for l in open(f"{D}/{stem}_{p}.csv").read().splitlines() if l.strip()]
        want = {r["rel_path"] for r in rows_out if r["pool"] == p and r[flag]}
        got = [l.split(",")[1] for l in lines]
        print(stem, p, "n", len(got), "set equal", set(got) == want, "dups", len(got) - len(set(got)),
              "rows identical to synth_all", all(allrows[l.split(",")[1]] == l for l in lines))
syn_rates = [r["dur"] / r["n_words"] for r in rows_out]
print("synthetic median s/word", statistics.median(syn_rates), "kept-only", statistics.median([r["dur"] / r["n_words"] for r in rows_out if r["kept"]]))
print("durations: min", min(r["dur"] for r in rows_out), "max", max(r["dur"] for r in rows_out),
      "n<1s", sum(r["dur"] < 1 for r in rows_out), "n>15", sum(r["dur"] > 15 for r in rows_out))
with open(f"{OUT}/recomputed.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows_out[0])); w.writeheader(); w.writerows(rows_out)
json.dump({"thr": thr, "rate": rate}, open(f"{OUT}/thr.json", "w"))

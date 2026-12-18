"""Audit part 1: thresholds, recompute keep/reject, CSV contents, durations."""
import csv, json, sys, glob, os, collections
import numpy as np, soundfile as sf
sys.path.insert(0, "/home/pa2753/auto-avsr-realtime")
sys.path.insert(0, "/scratch/pa2753/asr_aug/code")
import filter_synth as F
from asr_baselines.metrics import normalize, _levenshtein

D = "/scratch/pa2753/asr_aug/data"
real = F.judge_scores(f"{D}/judge_real_val.tsv")
print("n real val", len(real))
for k in ("wer", "ins", "cer"):
    v = np.array([x[k] for x in real.values()])
    print(k, "p95 linear", np.percentile(v, 95), "sorted top5", sorted(v)[-5:], "mean", v.mean())
thr = {k: float(np.percentile([v[k] for v in real.values()], 95)) for k in ("wer", "ins", "cer")}
ins = np.array([x["ins"] for x in real.values()])
print("ins histogram real val", collections.Counter(ins.tolist()))
pa = np.mean([v["wer"] <= thr["wer"] and v["ins"] <= thr["ins"] for v in real.values()])
pw = np.mean([v["wer"] <= thr["wer"] for v in real.values()])
pc = np.mean([v["cer"] <= thr["cer"] for v in real.values()])
print("real val pass: poolA rule", pa, "wer only", pw, "cer only", pc)
# corpus WER of judge on val
e = sum(_levenshtein(normalize(r["ref"]).split(), normalize(r["hyp"]).split()) for r in csv.DictReader(open(f"{D}/judge_real_val.tsv"), delimiter="\t"))
n = sum(len(normalize(r["ref"]).split()) for r in csv.DictReader(open(f"{D}/judge_real_val.tsv"), delimiter="\t"))
print("judge val corpus WER", e / n)
# same model on test (R seed1 test hyps)
tt = "/scratch/pa2753/asr_aug/runs/whisper_R_seed1/test_hyps.tsv"
test = F.judge_scores(tt)
for k in ("wer", "ins", "cer"):
    v = np.array([x[k] for x in test.values()])
    print("TEST", k, "p95", np.percentile(v, 95), "top5", sorted(v)[-5:])
print("test pass under val thresholds: A-rule", np.mean([v["wer"] <= thr["wer"] and v["ins"] <= thr["ins"] for v in test.values()]),
      "cer", np.mean([v["cer"] <= thr["cer"] for v in test.values()]))
# judge val tsv equal to R seed1 val_hyps?
rv = "/scratch/pa2753/asr_aug/runs/whisper_R_seed1/val_hyps.tsv"
a = [(r["ref"], r["hyp"]) for r in csv.DictReader(open(f"{D}/judge_real_val.tsv"), delimiter="\t")]
b = [(r["ref"], r["hyp"]) for r in csv.DictReader(open(rv), delimiter="\t")]
print("judge val == R1 val_hyps:", a == b)
# pooled val+test thresholds
allv = list(real.values()) + list(test.values())
for k in ("wer", "ins", "cer"):
    print("val+test p95", k, np.percentile([x[k] for x in allv], 95))

# ---- (b) recompute keep/reject
rate = json.load(open(f"{D}/real_rate.json"))["sec_per_word_median"]
info = json.load(open(f"{D}/synth_info.json"))
syn = F.judge_scores(f"{D}/judge_synth.tsv")
fc = {r["rel_path"]: r for r in csv.DictReader(open(f"{D}/filter_clips.csv"))}
mism = collections.Counter(); durdiff = []; srs = collections.Counter(); chans = collections.Counter()
shortest = []
recomp = {}
for i in info:
    path = f"{F.ROOT}/{F.SYNTH_DS}/{i['rel_path']}"
    j = syn[path]
    sfi = sf.info(path)
    srs[sfi.samplerate] += 1; chans[sfi.channels] += 1
    durdiff.append(sfi.duration - i["duration"])
    wav, sr = sf.read(path, dtype="float32")
    wav = wav.mean(axis=1) if wav.ndim > 1 else wav
    nw = len(i["norm"].split())
    ratio = i["duration"] / (nw * rate)
    spf = F.speech_fraction(wav, sr)
    why = []
    if not (F.DUR_LO <= ratio <= F.DUR_HI) or i["duration"] > F.MAX_SEC: why.append("dur")
    if spf < F.MIN_SPEECH_FRAC: why.append("silent")
    bad = (j["wer"] > thr["wer"] or j["ins"] > thr["ins"]) if i["pool"] == "A" else j["cer"] > thr["cer"]
    if bad: why.append("judge")
    recomp[i["rel_path"]] = why
    r = fc[i["rel_path"]]
    if r["reject"] != "+".join(why): mism["reject"] += 1
    if (r["kept"] == "True") != (not why): mism["kept"] += 1
    if abs(float(r["judge_cer"]) - round(j["cer"], 3)) > 1e-9: mism["cer"] += 1
    if abs(float(r["speech_frac"]) - round(spf, 3)) > 1e-9: mism["spf"] += 1
    shortest.append((sfi.duration, nw, i["pool"], i["norm"], r["kept"], r["reject"], round(spf, 3), np.abs(wav).max()))
print("mismatches vs filter_clips.csv", dict(mism), "n", len(info))
durdiff = np.array(durdiff)
print("sr", srs, "channels", chans, "wav-meta dur diff: max abs", np.abs(durdiff).max(), "mean", durdiff.mean())
shortest.sort()
print("shortest 8:"); [print(" ", x) for x in shortest[:8]]
print("longest 5:"); [print(" ", x) for x in shortest[-5:]]
print("peak<0.05 or clipping(>=0.999):", sum(1 for x in shortest if x[7] < 0.05), sum(1 for x in shortest if x[7] >= 0.999))
# CSV content checks
rows = {r[1]: r for r in F.read_rows(f"{D}/synth_all.csv")}
for flag, stem in (("kept", "synth_kept"), ("dur_kept", "synth_durkept")):
    for p in "AB":
        got = [r[1] for r in F.read_rows(f"{D}/{stem}_{p}.csv")]
        exp = [c for c, r in fc.items() if r["pool"] == p and r[flag] == "True"]
        exp2 = [c for c, w in recomp.items() if [x for x in info if x["rel_path"] == c][0]["pool"] == p and
                ((not w) if flag == "kept" else not ({"dur", "silent"} & set(w)))]
        print(stem, p, len(got), "== flags:", sorted(got) == sorted(exp), "== recomputed:", sorted(got) == sorted(exp2),
              "dupes", len(got) - len(set(got)))
# frames column
fr_bad = sum(1 for r in rows.values() if int(r[2]) != max(1, round(float([x for x in info if x['rel_path'] == r[1]][0]['duration']) * 25)))
print("frames != round(dur*25):", fr_bad, "max frames", max(int(r[2]) for r in rows.values()))
# SPM round trip
import sentencepiece as spm
sp = spm.SentencePieceProcessor(model_file=F.SPM)
bad = sum(1 for i in info if sp.decode([int(t) for t in rows[i["rel_path"]][3].split()]) != i["norm"])
print("SPM decode != norm:", bad)
# pool vs pool_*.json membership
pools = {e["norm"]: e["pool"] for p in "AB" for e in json.load(open(f"{D}/pool_{p}.json"))}
print("all pool sentences generated once:", collections.Counter(i["norm"] for i in info).most_common(1), len(set(i["norm"] for i in info)), len(pools),
      "pool label mismatch", sum(pools[i["norm"]] != i["pool"] for i in info))
print("ref x pool:", collections.Counter((i["ref"], i["pool"]) for i in info))

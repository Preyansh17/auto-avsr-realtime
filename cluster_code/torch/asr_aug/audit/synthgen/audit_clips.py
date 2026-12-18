"""Read-only audit: recompute per-clip audio stats + keep flags for the synthetic filter."""
import csv, glob, json, os, statistics, collections, importlib.util, sys
import numpy as np, soundfile as sf
import sentencepiece as spm
OUT = "/scratch/pa2753/asr_aug/audit/synthgen"
DATA = "/scratch/pa2753/asr_aug/data"; ROOT = "/scratch/pa2753/asr_aug/root"; GEN = "/scratch/pa2753/gen_runs"
LABELS = "/scratch/pa2753/avsr_realtime/labels/splitv1/merged"
REPO = "/home/pa2753/auto-avsr-realtime"
s = importlib.util.spec_from_file_location("m", f"{REPO}/asr_baselines/metrics.py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
normalize, lev = m.normalize, m._levenshtein
sp = spm.SentencePieceProcessor(model_file=f"{REPO}/spm/spm_unigram_1023.model")

def speech_fraction(wav, sr):
    n = int(0.025 * sr)
    if len(wav) < n: return 0.0
    frames = wav[: len(wav) // n * n].reshape(-1, n)
    db = 10 * np.log10(np.mean(frames ** 2, axis=1) + 1e-12)
    return float(np.mean((db > db.max() - 35) & (db > -60)))

def wer_parts(ref, hyp):
    r, h = ref.split(), hyp.split()
    d = [[(j, j) for j in range(len(h) + 1)]]
    for i in range(1, len(r) + 1):
        row = [(i, 0)]
        for j in range(1, len(h) + 1):
            sub = d[i-1][j-1][0] + (r[i-1] != h[j-1])
            row.append(min([(sub, d[i-1][j-1][1]), (d[i-1][j][0] + 1, d[i-1][j][1]), (row[j-1][0] + 1, row[j-1][1] + 1)]))
        d.append(row)
    return d[-1][-1][0], d[-1][-1][1], len(r), len(h)

def judge(tsv):
    out = {}
    for r in csv.DictReader(open(tsv), delimiter="\t"):
        ref, hyp = normalize(r["ref"]), normalize(r["hyp"])
        e, ins, n, _ = wer_parts(ref, hyp)
        out[r["path"]] = dict(wer=e/max(1,n), ins=ins, cer=lev(list(ref), list(hyp))/max(1,len(ref)), hyp=hyp, ref=ref)
    return out

# --- (c) real-train rate
rates = []
for line in open(f"{LABELS}/train_spm1023.csv").read().splitlines():
    if not line.strip(): continue
    ds, rel, fr, tok = line.split(",")[:4]
    wav = os.path.splitext(f"{ROOT}/{ds}/{rel}")[0] + ".wav"
    txt = sp.decode([int(t) for t in tok.split()])
    i = sf.info(wav)
    rates.append((i.duration / len(txt.split()), i.samplerate, i.duration, int(fr)/25))
r_med = statistics.median(x[0] for x in rates)
print("real train n", len(rates), "median s/word %.6f" % r_med, "sr", collections.Counter(x[1] for x in rates),
      "dur-vs-frames/25 max abs diff %.3f" % max(abs(x[2]-x[3]) for x in rates))
# also: mean, IQR of real rate, and val/test rates
for split in ("val","test"):
    rr=[]
    for line in open(f"{LABELS}/{split}_spm1023.csv").read().splitlines():
        ds, rel, fr, tok = line.split(",")[:4]
        wav = os.path.splitext(f"{ROOT}/{ds}/{rel}")[0] + ".wav"
        rr.append(sf.info(wav).duration / len(sp.decode([int(t) for t in tok.split()]).split()))
    print(split, "median s/word %.3f" % statistics.median(rr))
q = np.percentile([x[0] for x in rates], [5, 25, 50, 75, 95]); print("real train s/word pctl 5/25/50/75/95", np.round(q, 3).tolist())

# --- judge thresholds
real = judge(f"{DATA}/judge_real_val.tsv"); syn = judge(f"{DATA}/judge_synth.tsv")
thr = {k: float(np.percentile([v[k] for v in real.values()], 95)) for k in ("wer", "ins", "cer")}
print("thr", thr, "n real", len(real), "n syn", len(syn))
info = json.load(open(f"{DATA}/synth_info.json"))
allrows = {l.split(",")[1]: l.split(",") for l in open(f"{DATA}/synth_all.csv").read().splitlines() if l.strip()}
rows = []
spm_bad = frames_bad = 0
for i in info:
    path = f"{ROOT}/synth_higgs_b8/{i['rel_path']}"
    inf = sf.info(path)
    wav, sr = sf.read(path, dtype="float32")
    wav = wav.mean(axis=1) if wav.ndim > 1 else wav
    sf_ = speech_fraction(wav, sr)
    n_words = len(i["norm"].split())
    ratio = i["duration"] / (n_words * r_med)
    j = syn[path]
    why = []
    if not (0.5 <= ratio <= 2.0) or i["duration"] > 15.0: why.append("dur")
    if sf_ < 0.3: why.append("silent")
    bad = (j["wer"] > thr["wer"] or j["ins"] > thr["ins"]) if i["pool"] == "A" else j["cer"] > thr["cer"]
    if bad: why.append("judge")
    r = allrows[i["rel_path"]]
    if sp.decode([int(t) for t in r[3].split()]) != i["norm"]: spm_bad += 1
    if int(r[2]) != max(1, round(i["duration"] * 25)): frames_bad += 1
    rows.append(dict(rel_path=i["rel_path"], prompt_id=i["prompt_id"], pool=i["pool"], ref=i["ref"], norm=i["norm"],
                     meta_dur=i["duration"], wav_dur=round(inf.duration, 4), sr=inf.samplerate, ch=inf.channels, nframes=inf.frames,
                     subtype=inf.subtype, speech_frac=round(sf_, 4), dur_ratio=round(ratio, 4), peak=float(np.abs(wav).max()),
                     rms=float(np.sqrt(np.mean(wav**2))), judge_wer=round(j["wer"], 4), judge_ins=j["ins"], judge_cer=round(j["cer"], 4),
                     judge_hyp=j["hyp"], judge_ref=j["ref"], reject="+".join(why), kept=not why,
                     dur_kept=not ({"dur", "silent"} & set(why))))
print("spm decode mismatches", spm_bad, "frames mismatches", frames_bad)
os.makedirs(OUT, exist_ok=True)
with open(f"{OUT}/recomputed_clips.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("wrote", len(rows))

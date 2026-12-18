"""Audit part 2: threshold sensitivity, kept quality, judge errors on pool B, duration rule vs real distribution."""
import csv, json, sys, collections, statistics
import numpy as np, soundfile as sf
sys.path.insert(0, "/home/pa2753/auto-avsr-realtime")
sys.path.insert(0, "/scratch/pa2753/asr_aug/code")
import filter_synth as F
import sentencepiece as spm

D = "/scratch/pa2753/asr_aug/data"
sp = spm.SentencePieceProcessor(model_file=F.SPM)
L = "/scratch/pa2753/avsr_realtime/labels/splitv1/merged"
txt = {s: [sp.decode([int(t) for t in r[3].split()]) for r in F.read_rows(f"{L}/{s}_spm1023.csv")] for s in ("train", "val", "test")}
train_vocab = {w for s in txt["train"] for w in s.split()}
train_sents = set(txt["train"])
print("train vocab (label CSV)", len(train_vocab))

real = F.judge_scores(f"{D}/judge_real_val.tsv")
fc = list(csv.DictReader(open(f"{D}/filter_clips.csv")))
for c in fc:
    for k in ("judge_wer", "judge_cer", "dur_ratio", "duration", "speech_frac"): c[k] = float(c[k])
    c["judge_ins"] = int(c["judge_ins"])

# --- threshold sensitivity
def kept_counts(tw, ti, tc):
    out = {}
    for p in "AB":
        n = 0
        for c in fc:
            if c["pool"] != p or c["dur_kept"] != "True": continue
            bad = (c["judge_wer"] > tw or c["judge_ins"] > ti) if p == "A" else c["judge_cer"] > tc
            n += not bad
        out[p] = n
    return out
vw = sorted(v["wer"] for v in real.values()); vc = sorted(v["cer"] for v in real.values())
print("val sorted wer top3", vw[-3:], "cer top3", vc[-3:])
for name, t in [("used", (0.5762, 1.05, 0.5205)), ("3rd-largest", (vw[-3], 1.05, vc[-3])), ("2nd-largest", (vw[-2], 1.05, vc[-2])),
                ("test-derived p95", (0.5, 0.05, 0.3333)), ("ins>=1 reject", (0.5762, 0.5, 0.5205)), ("no-ins rule", (0.5762, 99, 0.5205))]:
    print("thresholds", name, t, "kept", kept_counts(*t))
# exclude val sentences seen verbatim in train
ex = [v for (p, v), s in zip(real.items(), txt["val"]) if s not in train_sents]
print("val clips whose sentence not in train:", len(ex), "p95 wer/cer", np.percentile([v["wer"] for v in ex], 95), np.percentile([v["cer"] for v in ex], 95))
# check order alignment of txt[val] with judge tsv
refs = [r["ref"] for r in csv.DictReader(open(f"{D}/judge_real_val.tsv"), delimiter="\t")]
print("val order aligned:", refs == txt["val"], "n val in train", sum(s in train_sents for s in txt["val"]))

# --- (d) quality of kept clips
def recall(t, h):
    tc, hc = collections.Counter(t.split()), collections.Counter(h.split())
    return sum((tc & hc).values()) / max(1, sum(tc.values()))
for c in fc:
    c["recall"] = recall(c["norm"], c["judge_hyp"])
    ws = c["norm"].split()
    iv = [w for w in ws if w in train_vocab]
    c["oov_frac"] = 1 - len(iv) / len(ws)
    hc = collections.Counter(c["judge_hyp"].split())
    c["iv_recall"] = (sum((collections.Counter(iv) & hc).values()) / len(iv)) if iv else float("nan")
kept = [c for c in fc if c["kept"] == "True"]
for p in "AB":
    k = sorted([c for c in kept if c["pool"] == p], key=lambda c: -c["judge_cer"])
    print(f"\n== pool {p} kept, highest judge CER (n kept {len(k)})")
    for c in k[:12]:
        print(f"  cer={c['judge_cer']:.3f} wer={c['judge_wer']:.3f} rec={c['recall']:.2f} r={c['dur_ratio']:.2f} | {c['norm']} || {c['judge_hyp']}")
    lo = [c for c in k if c["recall"] < 0.5]
    print(f"  pool {p} kept with word recall < 0.5: {len(lo)};  < 0.34: {sum(c['recall'] < 0.34 for c in k)};  recall==1: {sum(c['recall'] == 1 for c in k)}")
    print(f"  pool {p} kept dur_ratio>1.5: {sum(c['dur_ratio'] > 1.5 for c in k)}, <0.7: {sum(c['dur_ratio'] < 0.7 for c in k)}")
# pool B: in-vocab recall among kept vs rejected-by-judge-only
bk = [c for c in fc if c["pool"] == "B" and c["kept"] == "True"]
bj = [c for c in fc if c["pool"] == "B" and c["reject"] == "judge"]
def m(xs): xs = [x for x in xs if x == x]; return (round(float(np.mean(xs)), 3), len(xs))
print("\npool B in-vocab-word recall: kept", m([c["iv_recall"] for c in bk]), "judge-rejected", m([c["iv_recall"] for c in bj]))
print("pool B judge-rejected with all in-vocab target words recovered (iv_recall==1, >=2 iv words):",
      sum(1 for c in bj if c["iv_recall"] == 1 and sum(w in train_vocab for w in c["norm"].split()) >= 2), "of", len(bj))
print("pool B kept with iv_recall < 0.5:", sum(1 for c in bk if c["iv_recall"] == c["iv_recall"] and c["iv_recall"] < 0.5))
# kept rate vs OOV fraction in pool B
bins = [(0, 0.001), (0.001, 0.34), (0.34, 0.67), (0.67, 1.01)]
for lo_, hi in bins:
    cs = [c for c in fc if c["pool"] == "B" and c["dur_kept"] == "True" and lo_ <= c["oov_frac"] < hi]
    if cs: print(f"pool B oov_frac in [{lo_},{hi}): n={len(cs)} judge-pass {np.mean([c['kept']=='True' for c in cs]):.1%}")
# token-level OOV in kept B vs all B
def oovtok(cs): toks = [w for c in cs for w in c["norm"].split()]; return round(np.mean([w not in train_vocab for w in toks]), 3)
print("pool B OOV token frac: all", oovtok([c for c in fc if c["pool"] == "B"]), "kept", oovtok(bk), "durkept", oovtok([c for c in fc if c['pool']=='B' and c['dur_kept']=='True']))
print("distinct OOV word types: all B", len({w for c in fc if c['pool']=='B' for w in c['norm'].split() if w not in train_vocab}),
      "kept B", len({w for c in bk for w in c['norm'].split() if w not in train_vocab}))
# judge-rejected pool B examples with high in-vocab recall (likely fine audio)
print("\nexamples pool B judge-rejected with iv_recall==1:")
for c in [c for c in bj if c["iv_recall"] == 1][:10]:
    print(f"  cer={c['judge_cer']:.3f} | {c['norm']} || {c['judge_hyp']}")
print("\nexamples pool A judge-rejected (WER-based) with recall >= 0.8:")
aj = [c for c in fc if c["pool"] == "A" and c["reject"] == "judge"]
print(" n", len(aj), "recall>=0.8:", sum(c["recall"] >= 0.8 for c in aj), "rejected only by ins rule (wer<=thr):", sum(c["judge_wer"] <= 0.5762 for c in aj))
for c in [c for c in aj if c["judge_wer"] <= 0.5762][:8]:
    print(f"  wer={c['judge_wer']:.3f} ins={c['judge_ins']} | {c['norm']} || {c['judge_hyp']}")

# --- (c) duration rule vs real distribution
rate = json.load(open(f"{D}/real_rate.json"))["sec_per_word_median"]
for s in ("train", "val", "test"):
    rr = []
    for r, t in zip(F.read_rows(f"{L}/{s}_spm1023.csv"), txt[s]):
        wav = f"{F.ROOT}/{r[0]}/{r[1].rsplit('.', 1)[0]}.wav"
        rr.append(sf.info(wav).duration / len(t.split()) / rate)
    rr = np.array(rr)
    print(f"real {s}: ratio median {np.median(rr):.3f} p5 {np.percentile(rr,5):.3f} p95 {np.percentile(rr,95):.3f} min {rr.min():.3f} max {rr.max():.3f} outside[0.5,2] {np.mean((rr<0.5)|(rr>2)):.1%}")
syn_spw = [c["duration"] / len(c["norm"].split()) for c in fc]
print("synthetic sec/word median all", statistics.median(syn_spw), "kept", statistics.median([c["duration"] / len(c["norm"].split()) for c in kept]))
print("synthetic duration ratio p5/p50/p95 kept:", np.percentile([c["dur_ratio"] for c in kept], [5, 50, 95]))

import csv, collections
import sentencepiece as spm
sp = spm.SentencePieceProcessor(model_file="/home/pa2753/auto-avsr-realtime/spm/spm_unigram_1023.model")
V = {w for l in open("/scratch/pa2753/avsr_realtime/labels/splitv1/merged/train_spm1023.csv").read().splitlines()
     for w in sp.decode([int(t) for t in l.split(",")[3].split()]).split()}
R = list(csv.DictReader(open("/scratch/pa2753/asr_aug/audit/synth_filter/recomputed.csv")))
for r in R:
    for k in ("wer", "cer", "ratio", "sfrac"): r[k] = float(r[k])
    r["ins"] = int(r["ins"]); r["base"] = not ({"dur", "silent"} & set(r["reject"].split("+")))


def kept(t):
    out = {"A": set(), "B": set()}
    for r in R:
        if not r["base"]: continue
        ok = (r["wer"] <= t[0] and r["ins"] <= t[1]) if r["pool"] == "A" else r["cer"] <= t[2]
        if ok: out[r["pool"]].add(r["rel_path"])
    return out


ref = kept((0.5761904761904759, 1.0499999999999972, 0.5205459770114941))
alts = {"reported (linear p95, val, judge seed1)": (0.5761904761904759, 1.05, 0.5205459770114941),
        "p95 method=higher": (0.6667, 2, 0.5833), "p95 method=lower": (0.5714, 1, 0.5172),
        "same judge on TEST p95": (0.500, 0.05, 0.333), "R seed2 val p95": (0.576, 1.0, 0.452),
        "R seed3 val p95": (0.508, 0.05, 0.409),
        "bootstrap 2.5%": (0.2518, 0.0, 0.1830), "bootstrap 97.5%": (0.75, 2, 0.5882)}
for k, t in alts.items():
    o = kept(t)
    print(f"{k:42s} A kept {len(o['A']):4d} B kept {len(o['B']):4d} | overlap w/ reported: A {len(o['A'] & ref['A'])} B {len(o['B'] & ref['B'])}")
KB = [r for r in R if r["pool"] == "B" and r["kept"] == "True"]


def ivrec(r):
    iv = [w for w in r["norm"].split() if w in V]; h = set(r["hyp"].split())
    return None if not iv else sum(w in h for w in iv) / len(iv)


x = [ivrec(r) for r in KB]
print("kept B: in-vocab recall <0.5:", sum(1 for v in x if v is not None and v < 0.5), "of", len(KB),
      "; no in-vocab words:", sum(v is None for v in x))
KA = [r for r in R if r["pool"] == "A" and r["kept"] == "True"]
print("kept A WER dist: 0:", sum(r["wer"] == 0 for r in KA), " (0,0.25]:", sum(0 < r["wer"] <= 0.25 for r in KA),
      " (0.25,0.5):", sum(0.25 < r["wer"] < 0.5 for r in KA), " >=0.5:", sum(r["wer"] >= 0.5 for r in KA))
by = collections.defaultdict(list)
for r in R:
    if r["pool"] == "A" and r["base"]: by[len(r["norm"].split())].append("judge" in r["reject"])
print("A judge reject by #words:", {k: (len(v), round(sum(v) / len(v), 2)) for k, v in sorted(by.items())})
# OOV word-type coverage in kept B vs all B
allB = [r for r in R if r["pool"] == "B"]
types_all = collections.Counter(w for r in allB for w in r["norm"].split() if w not in V)
types_kept = collections.Counter(w for r in KB for w in r["norm"].split() if w not in V)
lost = [w for w in types_all if w not in types_kept]
print("pool B OOV word types:", len(types_all), "in kept B:", len(types_kept), "lost entirely:", len(lost), sorted(lost)[:40])
rate = {w: types_kept[w] / types_all[w] for w in types_all if types_all[w] >= 10}
lo = sorted(rate.items(), key=lambda kv: kv[1])[:12]
print("OOV words (>=10 occurrences) with lowest keep rate:", [(w, round(v, 2), types_all[w]) for w, v in lo])

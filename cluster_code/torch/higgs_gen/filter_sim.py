"""What if clips whose length is implausible for their text were discarded? Offline test on existing clips.
Expected length comes from the patient own real clips (duration ~ a + b*words), never from the synthetic clip
or its real pair, so the rule could be applied to any new sentence."""
import sys, numpy as np
sys.path.insert(0, "/scratch/pa2753/higgs_gen")
import compare_variants as cv

base = cv.load("R1_stitch5_s1")
xs, ys = [], []
for p in base["pairs"]:
    r = base["real"].get(p["real_path"])
    if r: xs.append(len(p["transcript"].split())); ys.append(cv.fl(r["duration_sec"]))
xs, ys = np.array(xs, float), np.array(ys)
b, a = np.polyfit(xs, ys, 1)
resid = np.log(ys) - np.log(a + b * xs)
print("real: duration ~ %.2f + %.2f*words  (n=%d); real length vs this rule, log-sd %.2f" % (a, b, len(xs), resid.std(ddof=1)))

def run(v):
    d = cv.load(v)
    rows = []
    for p in d["pairs"]:
        k = p["norm"]
        if k not in d["syn"] or k not in d["neural"]: continue
        s, n = d["syn"][k], d["neural"][k]
        exp = a + b * len(p["transcript"].split())
        real = d["real"].get(p["real_path"])
        rows.append((cv.fl(s["duration_sec"]) / exp, n, s, real, d["sim"]["titanet"].get(n["audio_path"], float("nan")), k))
    return rows

def summarize(rows):
    if len(rows) < 20: return None
    tot = sum(int(r[1]["n_ref"]) for r in rows)
    ratio_real = [cv.fl(r[2]["duration_sec"]) / cv.fl(r[3]["duration_sec"]) for r in rows if r[3]]
    lr = np.log(ratio_real)
    return dict(n=len(rows), wer=np.mean([cv.fl(r[1]["wer"]) for r in rows]),
                ins=sum(int(r[1]["n_ins"]) for r in rows) / tot, dele=sum(int(r[1]["n_del"]) for r in rows) / tot,
                tit=np.nanmean([r[4] for r in rows]), w20=float(np.mean((np.exp(lr) >= .8) & (np.exp(lr) <= 1.25))),
                logsd=float(lr.std(ddof=1)))

print("\nrule: keep clips with length <= K x expected (and >= 0.5x)")
print("%-16s %-6s %5s %5s %6s %6s %7s %7s %8s" % ("variant", "K", "kept", "wer", "ins", "del", "TitaNet", "w/in20", "len-logsd"))
for v in ["R1_stitch5_s1", "R1b_stitch10_s1", "R3_median5_s1", "R2_median1_s1"]:
    rows = run(v)
    for K in (None, 2.0, 1.6, 1.3):
        keep = rows if K is None else [r for r in rows if 0.5 <= r[0] <= K]
        s = summarize(keep)
        print("%-16s %-6s %4.0f%% %5.2f %6.2f %6.2f %7.3f %6.0f%% %8.2f" % (v, "none" if K is None else "<=%.1f" % K,
              100 * len(keep) / len(rows), s["wer"], s["ins"], s["dele"], s["tit"], 100 * s["w20"], s["logsd"]))
    print()

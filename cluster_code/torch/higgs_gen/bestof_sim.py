"""Best-of-3: per sentence, keep the seed whose length is closest to the text-only expected length.
Offline, on the three existing stitch5 seeds. The expected length is fit on the patient real clips only."""
import sys, numpy as np
sys.path.insert(0, "/scratch/pa2753/higgs_gen")
import compare_variants as cv

V = ["R1_stitch5_s1", "R1_stitch5_s2", "R1_stitch5_s3"]
D = {v: cv.load(v) for v in V}
base = D[V[0]]
xs = np.array([len(p["transcript"].split()) for p in base["pairs"] if p["real_path"] in base["real"]], float)
ys = np.array([cv.fl(base["real"][p["real_path"]]["duration_sec"]) for p in base["pairs"] if p["real_path"] in base["real"]])
b, a = np.polyfit(xs, ys, 1)

def stats(picks, label):
    """picks: list of (variant, pair) chosen per pair."""
    ns = [(D[v]["neural"][p["norm"]], D[v]["syn"][p["norm"]], D[v]["real"].get(p["real_path"]), D[v]["sim"]["titanet"].get(D[v]["neural"][p["norm"]]["audio_path"], float("nan")))
          for v, p in picks if p["norm"] in D[v]["neural"]]
    tot = sum(int(n[0]["n_ref"]) for n in ns)
    lr = np.log([cv.fl(n[1]["duration_sec"]) / cv.fl(n[2]["duration_sec"]) for n in ns if n[2]])
    print("%-34s n=%3d  wer %.2f  ins %.2f  del %.2f  TitaNet %.3f  within20 %3.0f%%  len-logsd %.2f" % (
        label, len(ns), np.mean([cv.fl(n[0]["wer"]) for n in ns]), sum(int(n[0]["n_ins"]) for n in ns) / tot,
        sum(int(n[0]["n_del"]) for n in ns) / tot, np.nanmean([n[3] for n in ns]),
        100 * np.mean((np.exp(lr) >= .8) & (np.exp(lr) <= 1.25)), lr.std(ddof=1)))

pairs = [p for p in base["pairs"] if all(p["norm"] in D[v]["neural"] for v in V)]
stats([(V[0], p) for p in pairs], "single seed (seed 1)")
stats([(V[1], p) for p in pairs], "single seed (seed 2)")
def closest(p):
    exp = a + b * len(p["transcript"].split())
    return min(V, key=lambda v: abs(np.log(cv.fl(D[v]["syn"][p["norm"]]["duration_sec"]) / exp)))
stats([(closest(p), p) for p in pairs], "best-of-3 by length (text-only rule)")
def worst(p):
    exp = a + b * len(p["transcript"].split())
    return max(V, key=lambda v: abs(np.log(cv.fl(D[v]["syn"][p["norm"]]["duration_sec"]) / exp)))
stats([(worst(p), p) for p in pairs], "worst-of-3 (sanity: should be worse)")
import random; random.seed(0)
stats([(random.choice(V), p) for p in pairs], "random seed per sentence")

"""Best-of-3 for M04, mirroring bestof_sim.py exactly (reuses compare_variants.load(), which
already handles the embedding-to-centroid similarity correctly): per real clip, keep whichever of
the 3 median1 seeds has the most plausible length for that TEXT (expected length fit on M04 real
clips only, never on the synthetic side), then compare against each single seed and median5.
"""
import sys

import numpy as np

sys.path.insert(0, "/scratch/pa2753/higgs_gen")
import compare_variants as cv  # noqa: E402

SEEDS = ["M_median1_s1", "M_median1_s2", "M_median1_s3"]
D = {v: cv.load(v) for v in SEEDS + ["M_median5_s1"]}
base = D[SEEDS[0]]

xs = np.array([len(p["transcript"].split()) for p in base["pairs"] if p["real_path"] in base["real"]], float)
ys = np.array([cv.fl(base["real"][p["real_path"]]["duration_sec"]) for p in base["pairs"] if p["real_path"] in base["real"]])
b, a = np.polyfit(xs, ys, 1)
print("M04 real: duration ~ %.2f + %.2f*words (n=%d)" % (a, b, len(xs)))


def stats(picks, label):
    ns = [(D[v]["neural"][p["norm"]], D[v]["syn"][p["norm"]], D[v]["real"].get(p["real_path"]),
           D[v]["sim"]["titanet"].get(D[v]["neural"][p["norm"]]["audio_path"], float("nan")))
          for v, p in picks if p["norm"] in D[v]["neural"] and p["norm"] in D[v]["syn"]]
    if len(ns) < 5:
        print(label, "n=%d (too few)" % len(ns))
        return
    tot = sum(int(n[0]["n_ref"]) for n in ns)
    lr = np.log([cv.fl(n[1]["duration_sec"]) / cv.fl(n[2]["duration_sec"]) for n in ns if n[2]])
    print("%-30s n=%3d  wer %.2f  ins %.2f  del %.2f  TitaNet %.3f  within20 %3.0f%%  len-logsd %.2f" % (
        label, len(ns), np.mean([cv.fl(n[0]["wer"]) for n in ns]), sum(int(n[0]["n_ins"]) for n in ns) / tot,
        sum(int(n[0]["n_del"]) for n in ns) / tot, np.nanmean([n[3] for n in ns]),
        100 * np.mean((np.exp(lr) >= .8) & (np.exp(lr) <= 1.25)), lr.std(ddof=1)))


norms2 = {q["norm"] for q in D[SEEDS[1]]["pairs"]}
norms3 = {q["norm"] for q in D[SEEDS[2]]["pairs"]}
pairs_common = [p for p in base["pairs"] if p["norm"] in norms2 and p["norm"] in norms3]
print("common pairs across 3 seeds:", len(pairs_common))

for v in SEEDS:
    stats([(v, p) for p in pairs_common], f"single seed ({v})")


def closest(p):
    exp = a + b * len(p["transcript"].split())
    return min(SEEDS, key=lambda v: abs(np.log(cv.fl(D[v]["syn"][p["norm"]]["duration_sec"]) / exp))
               if p["norm"] in D[v]["syn"] else 1e9)


stats([(closest(p), p) for p in pairs_common], "best-of-3 by length (M04)")

norms5 = {q["norm"] for q in D["M_median5_s1"]["pairs"]}
stats([("M_median5_s1", p) for p in pairs_common if p["norm"] in norms5], "median5 (single seed)")

"""Aggregate del/ins rates per exp1 condition (already-scored data, no new work) and put the WER
ranking next to PathBench's PER ranking from the same conditions, to see if they agree."""
import csv
from collections import defaultdict

rows = list(csv.DictReader(open("/scratch/pa2753/higgs_gen/exp1_scored.csv")))
by_cond = defaultdict(list)
for r in rows:
    by_cond[r["condition"]].append(r)

# PathBench PER pulled from out/exp1/items_summary.md, same run, for the side-by-side.
PATHBENCH_PER = {
    "bingge_1clip": 0.805, "bingge_stitch5": 0.834, "bingge_stitch10": 0.680,
    "bingge_lowpitch5": 0.868, "m04_median1": 0.685, "m04_median5": 0.759,
}
REAL_PER = {"bingge_1clip": 0.665, "bingge_stitch5": 0.665, "bingge_stitch10": 0.665,
            "bingge_lowpitch5": 0.665, "m04_median1": 0.66, "m04_median5": 0.66}

print(f"{'condition':20s} {'n':>3} {'wer':>6} {'del/word':>9} {'ins/word':>9}   {'PER':>6} {'real PER':>9}")
for cond, rs in by_cond.items():
    n = len(rs)
    n_ref_words = sum(len(r["ref"].split()) for r in rs)
    total_del = sum(int(r["del"]) for r in rs)
    total_ins = sum(int(r["ins"]) for r in rs)
    mean_wer = sum(float(r["wer"]) for r in rs) / n
    print(f"{cond:20s} {n:3d} {mean_wer:6.2f} {total_del / n_ref_words:9.2f} {total_ins / n_ref_words:9.2f}   "
          f"{PATHBENCH_PER[cond]:6.2f} {REAL_PER[cond]:9.2f}")

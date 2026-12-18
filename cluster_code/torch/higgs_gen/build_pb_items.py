"""Build a PathBench items CSV (source,speaker,severity,audio_path,transcript) covering the four
reference-strategy variants plus the best-of-3 (by length) selection, on patient bingge's own
sentences. This lets ArtP/DArtP be read on exactly the clips the voice/word-error/prosody numbers
already cover, and lets the ArtP-vs-DArtP disagreement on stitch10 be checked against a
length-filtered version of the same reference.

Real clips included once (severity tag "real"); each synthetic variant tagged by its own name.
"""
from __future__ import annotations

import csv
import sys

import numpy as np

sys.path.insert(0, "/scratch/pa2753/higgs_gen")
import compare_variants as cv  # noqa: E402

VARIANTS = ["R1_stitch5_s1", "R1b_stitch10_s1", "R2_median1_s1", "R3_median5_s1"]
SEEDS = ["R1_stitch5_s1", "R1_stitch5_s2", "R1_stitch5_s3"]
OUT = "/scratch/pa2753/pb_eval/patient_gen_items.csv"


def main() -> None:
    D = {v: cv.load(v) for v in set(VARIANTS + SEEDS)}
    base = D["R1_stitch5_s1"]

    xs = np.array([len(p["transcript"].split()) for p in base["pairs"] if p["real_path"] in base["real"]], float)
    ys = np.array([cv.fl(base["real"][p["real_path"]]["duration_sec"]) for p in base["pairs"] if p["real_path"] in base["real"]])
    b, a = np.polyfit(xs, ys, 1)

    rows = []
    seen_real = set()
    for p in base["pairs"]:
        if p["real_path"] not in seen_real and p["real_path"] in base["real"]:
            seen_real.add(p["real_path"])
            rows.append({"source": "real", "speaker": "bingge", "severity": "real",
                        "audio_path": p["real_path"], "transcript": p["transcript"]})

    for v in VARIANTS:
        for p in D[v]["pairs"]:
            if p["norm"] in D[v]["syn"]:
                rows.append({"source": "synthetic", "speaker": "bingge", "severity": v,
                            "audio_path": D[v]["syn"][p["norm"]]["audio_path"], "transcript": p["transcript"]})

    common = [p for p in base["pairs"] if all(p["norm"] in D[v]["syn"] for v in SEEDS)]
    for p in common:
        exp = a + b * len(p["transcript"].split())
        best = min(SEEDS, key=lambda v: abs(np.log(cv.fl(D[v]["syn"][p["norm"]]["duration_sec"]) / exp)))
        rows.append({"source": "synthetic", "speaker": "bingge", "severity": "stitch5_bestof3",
                    "audio_path": D[best]["syn"][p["norm"]]["audio_path"], "transcript": p["transcript"]})

    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["source", "speaker", "severity", "audio_path", "transcript"])
        w.writeheader()
        w.writerows(rows)
    import collections

    print("wrote", OUT, len(rows), "rows:", dict(collections.Counter(r["severity"] for r in rows)), flush=True)


if __name__ == "__main__":
    main()

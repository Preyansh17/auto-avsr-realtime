"""PathBench items for LP_low5_s1's full run (354 sentences, patient bingge), paired real vs
synthetic same-text -- the full-scale validation that was missing (only a 7-clip exp1 probe
existed before). Named distinctly from patient_gen_items.csv / m04_items.csv / torgo_items.csv /
exp1_items.csv per the shared-file-collision convention.
"""
import csv
import json

pairs = json.load(open("/scratch/pa2753/tts_eval/pairs_gen_LP_low5_s1.json"))

rows = []
seen_real = set()
for p in pairs:
    if p["real_path"] not in seen_real:
        seen_real.add(p["real_path"])
        rows.append({"source": "real", "speaker": "bingge", "severity": "real",
                    "audio_path": p["real_path"], "transcript": p["transcript"]})
    rows.append({"source": "synthetic", "speaker": "bingge", "severity": "LP_low5_s1",
                "audio_path": p["syn_path"], "transcript": p["transcript"]})

with open("/scratch/pa2753/pb_eval/lowpitch5_items.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["source", "speaker", "severity", "audio_path", "transcript"])
    w.writeheader()
    w.writerows(rows)

import collections
print("wrote", len(rows), "rows:", dict(collections.Counter(r["source"] for r in rows)))

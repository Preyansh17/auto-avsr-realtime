"""Build the PathBench items CSV for exp1 (41 reference-vocabulary-only clips, 6 conditions).
No matching real clip exists for these constructed sentences (paired real-vs-synth isn't
possible here), but ArtP/PER/DArtP all score from transcript+audio alone, so absolute scores are
still meaningful read against the real-speech baselines already established
(bingge real PER 0.665, M04 real PER 0.66).

Named exp1_items.csv, distinct from patient_gen_items.csv / m04_items.csv / torgo_items.csv the
other session uses, per the file-collision convention in the shared memory note.
"""
import csv
import glob

CONDITIONS = {
    "bingge_1clip": "bingge",
    "bingge_stitch5": "bingge",
    "bingge_stitch10": "bingge",
    "bingge_lowpitch5": "bingge",
    "m04_median1": "M04",
    "m04_median5": "M04",
}

rows = []
for cond, speaker in CONDITIONS.items():
    meta = glob.glob(f"/scratch/pa2753/gen_runs/EXP1_{cond}/synthetic/metadata/*.csv")[0]
    for r in csv.DictReader(open(meta)):
        rows.append({"source": "synthetic", "speaker": speaker, "severity": f"exp1_{cond}",
                    "audio_path": r["audio_path"], "transcript": r["transcript"]})

with open("/scratch/pa2753/pb_eval/exp1_items.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["source", "speaker", "severity", "audio_path", "transcript"])
    w.writeheader()
    w.writerows(rows)
print("wrote", len(rows), "rows to /scratch/pa2753/pb_eval/exp1_items.csv")

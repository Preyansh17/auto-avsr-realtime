"""Build a PathBench items CSV for the peer session's M04 (TORGO, severe) generation sweep:
real M04 + 4 reference-strategy variants (3 seeds of median1 + one median5), scored with the
same PathBench evaluator set used everywhere else in this eval (artp/dartp/per/dper/cpp/...).
"""
import csv

VARIANTS = ["M_median1_s1", "M_median1_s2", "M_median1_s3", "M_median5_s1"]
GEN = "/scratch/pa2753/gen_runs"

real = list(csv.DictReader(open(f"{GEN}/M_median1_s1/manifests/real_manifest.csv")))
print(f"real M04: {len(real)} clips")

out = [{"source": "real", "speaker": "M04", "severity": "severe",
        "audio_path": r["audio_path"], "transcript": r["transcript"]} for r in real]

for v in VARIANTS:
    import glob
    rows = [r for f in sorted(glob.glob(f"{GEN}/{v}/synthetic/metadata/*.csv")) for r in csv.DictReader(open(f))]
    print(f"{v}: {len(rows)} synthetic clips")
    out += [{"source": "synthetic", "speaker": "M04", "severity": v,
             "audio_path": r["audio_path"], "transcript": r["transcript"]} for r in rows]

with open("m04_items.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["source", "speaker", "severity", "audio_path", "transcript"])
    w.writeheader()
    w.writerows(out)
print(f"wrote m04_items.csv: {len(out)} rows")

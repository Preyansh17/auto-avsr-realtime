import csv
import glob
import json

p2r = json.load(open("/scratch/pa2753/gen_runs/M_median1_s1/manifests/prompt_to_real.json"))
real_by_path = {r["audio_path"]: r for r in csv.DictReader(open("/scratch/pa2753/gen_runs/M_median1_s1/manifests/real_manifest.csv"))}
m1 = {r["prompt_id"]: r for f in glob.glob("/scratch/pa2753/gen_runs/M_median1_s1/synthetic/metadata/*.csv") for r in csv.DictReader(open(f))}
m5 = {r["prompt_id"]: r for f in glob.glob("/scratch/pa2753/gen_runs/M_median5_s1/synthetic/metadata/*.csv") for r in csv.DictReader(open(f))}

out = []
for pid, real_path in p2r.items():
    if pid in m1 and pid in m5 and real_path in real_by_path:
        r = real_by_path[real_path]
        n = len(r["transcript"].split())
        out.append((n, float(r["duration_sec"]), float(m1[pid]["duration_sec"]), float(m5[pid]["duration_sec"]),
                    r["transcript"], real_path, m1[pid]["audio_path"], m5[pid]["audio_path"]))
out.sort(key=lambda x: x[0])
print(f"{'n':>2} {'real':>6} {'m1':>6} {'m5':>6} | text")
for row in out:
    n, rd, d1, d5, t = row[:5]
    print(f"{n:>2} {rd:6.2f} {d1:6.2f} {d5:6.2f} | {t[:50]}")

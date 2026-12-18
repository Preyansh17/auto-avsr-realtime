import csv, glob
for f in sorted(glob.glob("/scratch/pa2753/gen_runs/_smoke/*/synthetic/metadata/*.csv")):
    for r in csv.DictReader(open(f)):
        n = len(r["transcript"].split()); d = float(r["duration_sec"])
        print("%-15s sr=%s dur=%5.2fs words=%2d wps=%4.2f rms=%.3f gen=%ss  %s" % (r["variant"], r["sample_rate"], d, n, n / d, float(r["rms"]), r["gen_seconds"], r["transcript"][:40]))

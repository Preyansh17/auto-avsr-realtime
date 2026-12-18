"""Match real patient utterances to synthetic ones by normalized transcript."""
import csv
import glob
import json
import os
import sys

RUN = sys.argv[1]
OUT = sys.argv[2]

real = {}
for row in csv.DictReader(open(os.path.join(RUN, "manifests", "real_manifest.csv"))):
    real.setdefault(row["norm_transcript"], row)

syn = []
for path in glob.glob(os.path.join(RUN, "synthetic", "metadata", "*.csv")):
    syn.extend(csv.DictReader(open(path)))

pairs = []
for s in syn:
    m = real.get(s["norm_transcript"])
    if m and os.path.exists(s["audio_path"]) and os.path.exists(m["audio_path"]):
        pairs.append((m, s))

print("real utts: %d   synth utts: %d   matched pairs: %d" % (len(real), len(syn), len(pairs)))

rd = [float(m["duration_sec"]) for m, _ in pairs]
sd = [float(s["duration_sec"]) for _, s in pairs]
if pairs:
    print("mean duration  real %.2fs   synth %.2fs   ratio %.3f"
          % (sum(rd) / len(rd), sum(sd) / len(sd), (sum(sd) / len(sd)) / (sum(rd) / len(rd))))
    longer = sum(1 for a, b in zip(rd, sd) if b > a)
    print("synth longer than real in %d/%d pairs" % (longer, len(pairs)))

pairs.sort(key=lambda p: -float(p[0]["duration_sec"]))
for m, s in pairs[:10]:
    print("  real %6.2fs  synth %6.2fs  | %s"
          % (float(m["duration_sec"]), float(s["duration_sec"]), m["transcript"][:60]))

json.dump(
    [
        {
            "transcript": m["transcript"],
            "norm": m["norm_transcript"],
            "real_path": m["audio_path"],
            "syn_path": s["audio_path"],
            "real_dur": float(m["duration_sec"]),
            "syn_dur": float(s["duration_sec"]),
            "real_split": m["split"],
        }
        for m, s in pairs
    ],
    open(OUT, "w"),
    indent=1,
)
print("wrote", OUT)

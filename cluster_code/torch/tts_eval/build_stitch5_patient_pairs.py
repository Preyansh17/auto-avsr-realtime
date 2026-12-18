"""Build real/synthetic pairs for stitch5 clips generated on the patient's OWN sentences
(gen_runs/R1_stitch5_s1), matching pairs_patient_base.json's format so make_listening_test.py
(the paired builder) can be reused unmodified. Unlike the earlier stitch5 listening test,
this needs no length filter or hidden transcript workaround, because the synthetic clips
say the same sentences as the real ones.
"""
import csv
import glob
import json

BASE_PAIRS = "/scratch/pa2753/tts_eval/pairs_patient_base.json"
SYN_GLOB = "/scratch/pa2753/gen_runs/R1_stitch5_s1/synthetic/metadata/*.csv"
OUT = "/scratch/pa2753/tts_eval/pairs_patient_stitch5_ownsent.json"


def dur(path):
    import wave
    with wave.open(path, "rb") as w:
        return w.getnframes() / float(w.getframerate())


base = json.load(open(BASE_PAIRS))
real_by_norm = {p["norm"]: p for p in base}

syn_rows = [r for f in sorted(glob.glob(SYN_GLOB)) for r in csv.DictReader(open(f))]
print(f"{len(syn_rows)} synthetic clips, {len(real_by_norm)} real (norm) sentences available")

pairs = []
missing = 0
for r in syn_rows:
    norm = r["norm_transcript"]
    real = real_by_norm.get(norm)
    if not real:
        missing += 1
        continue
    pairs.append({
        "transcript": r["transcript"],
        "norm": norm,
        "real_path": real["real_path"],
        "syn_path": r["audio_path"],
        "real_dur": real["real_dur"],
        "syn_dur": float(r["duration_sec"]),
        "real_split": real.get("real_split", "train"),
    })

print(f"matched {len(pairs)} pairs, {missing} synthetic clips had no matching real sentence")
json.dump(pairs, open(OUT, "w"), indent=1)

durs_ratio = [p["syn_dur"] / p["real_dur"] for p in pairs if p["real_dur"] > 0]
import statistics as st
print(f"syn/real duration ratio: median {st.median(durs_ratio):.2f}, "
      f"within +-20%: {100*sum(1 for r in durs_ratio if 0.8<=r<=1.2)/len(durs_ratio):.0f}%")
print(f"wrote {OUT}")

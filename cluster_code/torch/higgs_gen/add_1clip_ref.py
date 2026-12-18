"""Add the original 1-clip-by-duration reference (patient_base's) to refs.json, the same way
make_refs.py copied stitch5/stitch10. It was never copied before because nothing needed to
regenerate against it -- exp1/exp2 (word-recombination and unseen-sentence probes) do.

Only reads /scratch/th3482; writes /scratch/pa2753.
"""
import csv
import json
import shutil

TH = "/scratch/th3482/TORGO/runs/patient_higgs_whisper_20260702_072656"
OUT = "/scratch/pa2753/gen_runs/_refs"

ref = list(csv.DictReader(open(f"{TH}/manifests/references.csv")))[0]
dst = f"{OUT}/original_1clip.wav"
shutil.copyfile(ref["audio_path"], dst)

info = json.load(open(f"{OUT}/refs.json"))
info["original_1clip"] = {
    "audio_path": dst,
    "transcript": ref["transcript"],
    "source_audio_paths": [ref["audio_path"]],
    "duration_sec": float(ref["duration_sec"]),
    "origin": ref["audio_path"],
}
json.dump(info, open(f"{OUT}/refs.json", "w"), indent=2)
print("added original_1clip:", info["original_1clip"]["transcript"], info["audio_path"])

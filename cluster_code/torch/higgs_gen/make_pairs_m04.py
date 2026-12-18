"""Pair each M04 synthetic clip with its own real recording (1:1 by utt_id, via the
prompt_to_real.json map build_plan_speaker.py wrote), not by deduped sentence text like
make_pairs.py does for the patient. TORGO real data is small (69 clips, 51 unique sentences),
so keeping every real take rather than deduping is worth more than tidy pairing.

Writes /scratch/pa2753/tts_eval/pairs_gen_<variant>.json in the same format make_pairs.py uses.
"""
from __future__ import annotations

import csv
import glob
import json
import os

GEN = "/scratch/pa2753/gen_runs"
OUT = "/scratch/pa2753/tts_eval"
VARIANTS = ["M_median1_s1", "M_median1_s2", "M_median1_s3", "M_median5_s1"]


def main() -> None:
    for v in VARIANTS:
        root = f"{GEN}/{v}"
        p2r = json.load(open(f"{root}/manifests/prompt_to_real.json"))
        real = {r["utt_id"]: r for r in csv.DictReader(open(f"{root}/manifests/real_manifest.csv"))}
        real_by_path = {r["audio_path"]: r for r in real.values()}
        pairs = []
        for f in glob.glob(f"{root}/synthetic/metadata/*.csv"):
            for row in csv.DictReader(open(f)):
                real_path = p2r.get(row["prompt_id"])
                if not real_path or real_path not in real_by_path or not os.path.exists(row["audio_path"]):
                    continue
                r = real_by_path[real_path]
                pairs.append({"transcript": row["transcript"], "norm": row["norm_transcript"],
                             "real_path": real_path, "syn_path": row["audio_path"], "real_dur": float(r["duration_sec"])})
        json.dump(pairs, open(f"{OUT}/pairs_gen_{v}.json", "w"))
        print(f"{v:16s} {len(pairs):4d} pairs", flush=True)


if __name__ == "__main__":
    main()

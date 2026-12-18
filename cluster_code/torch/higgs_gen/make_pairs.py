"""Pair every generated clip with the real recording of the same sentence.

For each variant under /scratch/pa2753/gen_runs, writes /scratch/pa2753/tts_eval/pairs_gen_<variant>.json
in the format prosody_metrics_v2 reads (transcript, norm, real_path, syn_path). Real clips come from
pairs_patient_base.json, so the pairs are identical to the baseline run's; only the synthetic side differs.
Sentences a variant did not generate (the sampling tests cover 120 of 308) are simply left out.
"""
from __future__ import annotations

import csv
import glob
import json
import os

GEN = "/scratch/pa2753/gen_runs"
BASE_PAIRS = "/scratch/pa2753/tts_eval/pairs_patient_base.json"
OUT = "/scratch/pa2753/tts_eval"


def norm_of(text: str) -> str:
    import re

    t = re.sub(r"\[[^\]]+\]", " ", text.replace("﻿", " "))
    t = re.sub(r"[^A-Za-z0-9']+", " ", t)
    return re.sub(r"\s+", " ", t).strip().lower()


def main() -> None:
    base = json.load(open(BASE_PAIRS))
    for vdir in sorted(glob.glob(f"{GEN}/*/")):
        variant = os.path.basename(vdir.rstrip("/"))
        if variant.startswith("_") or variant.startswith("M_") or not os.path.isdir(f"{vdir}synthetic/metadata"):
            continue  # M_* is TORGO speaker M04, paired separately by make_pairs_m04.py (different real manifest)
        syn = {}
        for f in glob.glob(f"{vdir}synthetic/metadata/*.csv"):
            for r in csv.DictReader(open(f)):
                if os.path.exists(r["audio_path"]):
                    syn[r["norm_transcript"]] = r["audio_path"]
        pairs = [{"transcript": p["transcript"], "norm": p["norm"], "real_path": p["real_path"],
                  "syn_path": syn[p["norm"]]} for p in base if p["norm"] in syn]
        json.dump(pairs, open(f"{OUT}/pairs_gen_{variant}.json", "w"))
        print(f"{variant:18s} {len(syn):4d} synthetic clips -> {len(pairs):4d} pairs", flush=True)


if __name__ == "__main__":
    main()

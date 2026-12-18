"""Plan for the low-pitch reference test (item 3): same 308 patient sentences as build_plan.py
(reuses sentences.json so results are directly comparable / poolable with the earlier variants),
lowpitch1 and lowpitch5 references, default sampling, seed 1 only (seed noise on this scale was
already characterized by R1_stitch5_s1/s2/s3).
"""
from __future__ import annotations

import json
import os

import build_plan as bp

VARIANTS = [("LP_low1_s1", "lowpitch1", bp.SEED1), ("LP_low5_s1", "lowpitch5", bp.SEED1)]


def main() -> None:
    refs = json.load(open(f"{bp.REFS}/refs.json"))
    sentences = json.load(open(f"{bp.GEN}/sentences.json"))
    real_rows = list(__import__("csv").DictReader(open(f"{bp.TH_BASE}/manifests/real_manifest.csv")))

    units = []
    for name, ref_key, seed_base in VARIANTS:
        ref = refs[ref_key]
        root = f"{bp.GEN}/{name}"
        os.makedirs(f"{root}/manifests", exist_ok=True)
        with open(f"{root}/manifests/real_manifest.csv", "w", newline="") as f:
            w = __import__("csv").DictWriter(f, fieldnames=list(real_rows[0].keys()))
            w.writeheader()
            w.writerows(real_rows)
        with open(f"{root}/manifests/references.csv", "w", newline="") as f:
            w = __import__("csv").DictWriter(f, fieldnames=["utt_id", "speaker", "severity", "split", "transcript",
                                                             "audio_path", "duration_sec", "selection",
                                                             "stitched_reference_count", "stitched_source_audio_paths"])
            w.writeheader()
            w.writerow({"utt_id": f"ref_{ref_key}", "speaker": "bingge", "severity": "patient", "split": "train",
                        "transcript": ref["transcript"], "audio_path": ref["audio_path"],
                        "duration_sec": ref["duration_sec"], "selection": ref_key,
                        "stitched_reference_count": len(ref["source_audio_paths"]),
                        "stitched_source_audio_paths": "|".join(ref["source_audio_paths"])})
        chunks = [sentences[i : i + bp.CHUNK] for i in range(0, len(sentences), bp.CHUNK)]
        for ci, chunk in enumerate(chunks):
            units.append({
                "name": f"{name}__c{ci}", "variant": name, "out_root": root, "speaker": "bingge",
                "ref_wav": ref["audio_path"], "ref_text": ref["transcript"],
                "ref_count": len(ref["source_audio_paths"]),
                "params": dict(bp.DEFAULT), "system_prompt": bp.SYSTEM, "seed_base": seed_base,
                "prompts": [{"prompt_id": s["prompt_id"], "text": s["text"]} for s in chunk],
            })

    json.dump({"model_path": bp.MODEL, "units": units}, open(f"{bp.GEN}/plan_lowpitch.json", "w"), indent=1)
    total = sum(len(u["prompts"]) for u in units)
    print(f"{len(units)} work units, {total} clips total", flush=True)


if __name__ == "__main__":
    main()

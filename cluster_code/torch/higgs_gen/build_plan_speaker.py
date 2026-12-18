"""Generation plan for one TORGO speaker (item 4: does the patient's winning recipe generalize?).

Unlike build_plan.py (which dedups the patient's 354 pairs down to 308 unique sentences), this
uses every real training row directly as its own prompt -- TORGO speakers have far fewer clips
(M04: 69), so keeping duplicated sentences (different real takes of the same text) is worth the
data rather than losing it to dedup.

Variants, all on speaker M04, default sampling:
  M_median1_s1/s2/s3   the single real clip closest to M04's own median pitch/pace, 3 seeds
                       (so a best-of-3 length selection can be built, same as the patient test)
  M_median5_s1         5 such clips stitched

Only reads /scratch/th3482; writes /scratch/pa2753/gen_runs.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os

TH_RUN = "/scratch/th3482/TORGO/runs/torgo_higgs_whisper_20260702_021056"
GEN = "/scratch/pa2753/gen_runs"
REFS = f"{GEN}/_refs"
MODEL = "bosonai/higgs-audio-v2-generation-3B-base"
SPEAKER = "M04"
DEFAULT = {"temperature": 1.0, "top_k": 50, "top_p": 0.95, "max_new_tokens": 2048,
           "ras_win_len": 7, "ras_win_max_num_repeat": 2}
SYSTEM = "Generate audio following instruction"
SEED1 = 260619825
CHUNK = 35

VARIANTS = [
    ("M_median1_s1", f"{SPEAKER}_median1", SEED1),
    ("M_median1_s2", f"{SPEAKER}_median1", SEED1 + 1),
    ("M_median1_s3", f"{SPEAKER}_median1", SEED1 + 2),
    ("M_median5_s1", f"{SPEAKER}_median5", SEED1),
]


def stable_id(*parts: str, length: int = 16) -> str:
    h = hashlib.sha1()
    for part in parts:
        h.update(part.encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()[:length]


def main() -> None:
    refs = json.load(open(f"{REFS}/refs.json"))
    real_rows = [r for r in csv.DictReader(open(f"{TH_RUN}/manifests/real_manifest.csv"))
                 if r["speaker"] == SPEAKER]
    train = [r for r in real_rows if r["split"] == "train"]
    print(f"{SPEAKER}: {len(train)} real training clips ({len({r['norm_transcript'] for r in train})} unique sentences)",
          flush=True)

    units = []
    for name, ref_key, seed_base in VARIANTS:
        ref = refs[ref_key]
        root = f"{GEN}/{name}"
        os.makedirs(f"{root}/manifests", exist_ok=True)
        with open(f"{root}/manifests/real_manifest.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(real_rows[0].keys()))
            w.writeheader()
            w.writerows(real_rows)
        with open(f"{root}/manifests/references.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["utt_id", "speaker", "severity", "split", "transcript", "audio_path",
                                              "duration_sec", "selection", "stitched_reference_count",
                                              "stitched_source_audio_paths"])
            w.writeheader()
            w.writerow({"utt_id": f"ref_{ref_key}", "speaker": SPEAKER, "severity": "torgo", "split": "train",
                        "transcript": ref["transcript"], "audio_path": ref["audio_path"],
                        "duration_sec": ref["duration_sec"], "selection": ref_key,
                        "stitched_reference_count": len(ref["source_audio_paths"]),
                        "stitched_source_audio_paths": "|".join(ref["source_audio_paths"])})
        # One prompt per real row (utt_id gives uniqueness even for duplicated text).
        prompts = [{"prompt_id": stable_id("gen", SPEAKER, r["utt_id"], length=12), "text": r["transcript"],
                   "real_utt_id": r["utt_id"], "real_audio_path": r["audio_path"]} for r in train]
        chunks = [prompts[i : i + CHUNK] for i in range(0, len(prompts), CHUNK)]
        for ci, chunk in enumerate(chunks):
            units.append({
                "name": f"{name}__c{ci}", "variant": name, "out_root": root, "speaker": SPEAKER,
                "ref_wav": ref["audio_path"], "ref_text": ref["transcript"],
                "ref_count": len(ref["source_audio_paths"]),
                "params": dict(DEFAULT), "system_prompt": SYSTEM, "seed_base": seed_base,
                "prompts": [{"prompt_id": p["prompt_id"], "text": p["text"]} for p in chunk],
            })
        with open(f"{root}/manifests/prompt_to_real.json", "w") as f:
            json.dump({p["prompt_id"]: p["real_audio_path"] for p in prompts}, f)

    json.dump({"model_path": MODEL, "units": units}, open(f"{GEN}/plan_{SPEAKER}.json", "w"), indent=1)
    total = sum(len(u["prompts"]) for u in units)
    print(f"{len(units)} work units, {total} clips total", flush=True)
    for name, *_ in VARIANTS:
        n = sum(len(u["prompts"]) for u in units if u["variant"] == name)
        print(f"  {name:16s} {n} clips", flush=True)


if __name__ == "__main__":
    main()

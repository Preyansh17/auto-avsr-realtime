"""Exp 1: for each of 6 reference conditions, generate 4-8 NEW sentences built only from words
that appear in that reference's own source transcript(s). Tests whether Higgs can recombine
vocabulary it was already given, as opposed to producing genuinely new words correctly.

Every sentence was hand-checked against its condition's vocabulary (validated with a word-set
diff before this script was written); see exp1_sentences.json for the vocab lists themselves.

Only reads /scratch/th3482; writes /scratch/pa2753/gen_runs/EXP1_<condition>/.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os

GEN = "/scratch/pa2753/gen_runs"
REFS = f"{GEN}/_refs"
MODEL = "bosonai/higgs-audio-v2-generation-3B-base"
SEED1 = 260619825
DEFAULT = {"temperature": 1.0, "top_k": 50, "top_p": 0.95, "max_new_tokens": 2048,
           "ras_win_len": 7, "ras_win_max_num_repeat": 2}
SYSTEM = "Generate audio following instruction"

BINGGE_REAL_MANIFEST = "/scratch/th3482/TORGO/runs/patient_higgs_whisper_20260702_072656/manifests/real_manifest.csv"
M04_REAL_MANIFEST = "/scratch/th3482/TORGO/runs/torgo_higgs_whisper_20260702_021056/manifests/real_manifest.csv"

# condition name -> (refs.json key, speaker, real_manifest to carry along for the eval scripts)
CONDITIONS = {
    "bingge_1clip": ("original_1clip", "bingge", BINGGE_REAL_MANIFEST),
    "bingge_stitch5": ("stitch5", "bingge", BINGGE_REAL_MANIFEST),
    "bingge_stitch10": ("stitch10", "bingge", BINGGE_REAL_MANIFEST),
    "bingge_lowpitch5": ("lowpitch5", "bingge", BINGGE_REAL_MANIFEST),
    "m04_median1": ("M04_median1", "M04", M04_REAL_MANIFEST),
    "m04_median5": ("M04_median5", "M04", M04_REAL_MANIFEST),
}


def stable_id(*parts: str, length: int = 16) -> str:
    h = hashlib.sha1()
    for part in parts:
        h.update(part.encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()[:length]


def main() -> None:
    refs = json.load(open(f"{REFS}/refs.json"))
    sentences = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "exp1_sentences.json")))
    units = []
    for cond, (ref_key, speaker, real_manifest) in CONDITIONS.items():
        ref = refs[ref_key]
        root = f"{GEN}/EXP1_{cond}"
        os.makedirs(f"{root}/manifests", exist_ok=True)
        rows = list(csv.DictReader(open(real_manifest)))
        rows = [r for r in rows if r["speaker"] == speaker] if "speaker" in rows[0] else rows
        with open(f"{root}/manifests/real_manifest.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        with open(f"{root}/manifests/references.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["utt_id", "speaker", "severity", "split", "transcript", "audio_path",
                                              "duration_sec", "selection", "stitched_reference_count",
                                              "stitched_source_audio_paths"])
            w.writeheader()
            w.writerow({"utt_id": f"ref_{ref_key}", "speaker": speaker, "severity": "n/a", "split": "train",
                        "transcript": ref["transcript"], "audio_path": ref["audio_path"],
                        "duration_sec": ref["duration_sec"], "selection": f"exp1_{ref_key}",
                        "stitched_reference_count": len(ref["source_audio_paths"]),
                        "stitched_source_audio_paths": "|".join(ref["source_audio_paths"])})
        prompts = [{"prompt_id": stable_id("exp1", cond, s, length=12), "text": s}
                   for s in sentences[cond]["sentences"]]
        with open(f"{root}/manifests/exp1_vocab.json", "w") as f:
            json.dump(sentences[cond], f, indent=1)
        units.append({
            "name": f"EXP1_{cond}", "variant": f"EXP1_{cond}", "out_root": root, "speaker": speaker,
            "ref_wav": ref["audio_path"], "ref_text": ref["transcript"], "ref_count": len(ref["source_audio_paths"]),
            "params": dict(DEFAULT), "system_prompt": SYSTEM, "seed_base": SEED1, "prompts": prompts,
        })

    json.dump({"model_path": MODEL, "units": units}, open(f"{GEN}/plan_exp1.json", "w"), indent=1)
    total = sum(len(u["prompts"]) for u in units)
    print(f"{len(units)} conditions, {total} clips total", flush=True)
    for u in units:
        print(f"  {u['variant']:22s} {len(u['prompts'])} sentences  ref={u['ref_text'][:40]!r}", flush=True)


if __name__ == "__main__":
    main()

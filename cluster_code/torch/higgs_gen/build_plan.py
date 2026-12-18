"""Lay out the generation experiments: per-variant run folders (in the format the v2 evaluation
already reads) and one plan.json of small work units.

Everything is patient bingge, using the 308 unique sentences behind the 354 real/synthetic
pairs of the baseline run, so every variant is paired with real clips and with every other
variant on identical text.

Variants
  Reference strategy (default sampling, seed 1)
    R1_stitch5_s1      5 stitched clips   (the reference used by the earlier stitch5 run)
    R1b_stitch10_s1    10 stitched clips  (earlier stitch10 run)
    R2_median1_s1      the one real clip closest to the patient's median pitch / pace
    R3_median5_s1      the 5 closest such clips, stitched
  Seed noise (same as R1, different seeds): R1_stitch5_s2, R1_stitch5_s3
  Sampling tests (stitch5 reference, seed 1, first 120 sentences): S_ras_off, S_temp07,
    S_temp13, S_scene   -- to be read against R1_stitch5_s1 on the same 120 sentences.

Only READS /scratch/th3482 (the real manifest); writes /scratch/pa2753/gen_runs.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil

TH_BASE = "/scratch/th3482/TORGO/runs/patient_higgs_whisper_20260702_072656"
PAIRS = "/scratch/pa2753/tts_eval/pairs_patient_base.json"
GEN = "/scratch/pa2753/gen_runs"
REFS = f"{GEN}/_refs"
MODEL = "bosonai/higgs-audio-v2-generation-3B-base"

DEFAULT = {"temperature": 1.0, "top_k": 50, "top_p": 0.95, "max_new_tokens": 2048,
           "ras_win_len": 7, "ras_win_max_num_repeat": 2}
SYSTEM = "Generate audio following instruction"
SCENE = (SYSTEM + "\n\n<|scene_desc_start|>\nA speaker with dysarthria: slow, effortful, imprecise "
         "articulation, with irregular rhythm and pauses.\n<|scene_desc_end|>")
SEED1 = 260619825
N_SAMPLING = 120
CHUNK = 77          # clips per work unit for the full-size variants
SAMPLING_CHUNK = 60

# name, reference key, parameter overrides, system prompt, seed base, sentences (None = all)
VARIANTS = [
    ("R1_stitch5_s1", "stitch5", {}, SYSTEM, SEED1, None),
    ("R1b_stitch10_s1", "stitch10", {}, SYSTEM, SEED1, None),
    ("R2_median1_s1", "median1", {}, SYSTEM, SEED1, None),
    ("R3_median5_s1", "median5", {}, SYSTEM, SEED1, None),
    ("R1_stitch5_s2", "stitch5", {}, SYSTEM, SEED1 + 1, None),
    ("R1_stitch5_s3", "stitch5", {}, SYSTEM, SEED1 + 2, None),
    # RAS is applied only when ras_win_len is not None (generation_higgs_audio_v2.py:363), so
    # "off" is None. 0 would NOT disable it: audio_input_ids[:, -0:, :] is the whole history.
    ("S_ras_off", "stitch5", {"ras_win_len": None}, SYSTEM, SEED1, N_SAMPLING),
    ("S_temp07", "stitch5", {"temperature": 0.7}, SYSTEM, SEED1, N_SAMPLING),
    ("S_temp13", "stitch5", {"temperature": 1.3}, SYSTEM, SEED1, N_SAMPLING),
    ("S_scene", "stitch5", {}, SCENE, SEED1, N_SAMPLING),
]


def stable_id(*parts: str, length: int = 16) -> str:
    h = hashlib.sha1()
    for part in parts:
        h.update(part.encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()[:length]


def main() -> None:
    refs = json.load(open(f"{REFS}/refs.json"))
    pairs = json.load(open(PAIRS))
    seen, sentences = set(), []
    for p in pairs:
        if p["norm"] in seen:
            continue
        seen.add(p["norm"])
        sentences.append({"prompt_id": stable_id("gen", p["norm"], length=12), "text": p["transcript"],
                          "norm": p["norm"]})
    # A fixed pseudo-random order, so the 120-sentence sampling subset is not the first-listed ones.
    sentences.sort(key=lambda s: hashlib.md5(s["prompt_id"].encode()).hexdigest())
    print(f"{len(sentences)} unique sentences; sampling subset = first {N_SAMPLING}", flush=True)

    real_rows = list(csv.DictReader(open(f"{TH_BASE}/manifests/real_manifest.csv")))
    units = []
    for name, ref_key, overrides, system, seed_base, n_sent in VARIANTS:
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
            w.writerow({"utt_id": f"ref_{ref_key}", "speaker": "bingge", "severity": "patient", "split": "train",
                        "transcript": ref["transcript"], "audio_path": ref["audio_path"],
                        "duration_sec": ref["duration_sec"], "selection": ref_key,
                        "stitched_reference_count": len(ref["source_audio_paths"]),
                        "stitched_source_audio_paths": "|".join(ref["source_audio_paths"])})
        sents = sentences if n_sent is None else sentences[:n_sent]
        size = CHUNK if n_sent is None else SAMPLING_CHUNK
        chunks = [sents[i : i + size] for i in range(0, len(sents), size)]
        for ci, chunk in enumerate(chunks):
            units.append({
                "name": f"{name}__c{ci}", "variant": name, "out_root": root, "speaker": "bingge",
                "ref_wav": ref["audio_path"], "ref_text": ref["transcript"],
                "ref_count": len(ref["source_audio_paths"]),
                "params": {**DEFAULT, **overrides}, "system_prompt": system, "seed_base": seed_base,
                "prompts": [{"prompt_id": s["prompt_id"], "text": s["text"]} for s in chunk],
            })
    # Largest first, so the last units to finish are the small ones.
    units.sort(key=lambda u: -len(u["prompts"]))
    json.dump({"model_path": MODEL, "units": units}, open(f"{GEN}/plan.json", "w"), indent=1)
    json.dump(sentences, open(f"{GEN}/sentences.json", "w"), indent=1)
    total = sum(len(u["prompts"]) for u in units)
    print(f"{len(units)} work units, {total} clips total", flush=True)
    for name, *_ in VARIANTS:
        n = sum(len(u["prompts"]) for u in units if u["variant"] == name)
        print(f"  {name:18s} {n} clips", flush=True)


if __name__ == "__main__":
    main()

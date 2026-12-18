"""Exp1-GT: ground-truth version of exp1. Instead of hand-built reference-vocab sentences (no
real recording to check against), use REAL sentences (already recorded) whose full wordset is
covered by the condition's reference-clip vocabulary. Every synthetic clip generated here has a
real recording of the exact same sentence to compare against directly (duration, voice-match,
PathBench paired real-vs-synth) -- unlike original exp1.

Scoped to bingge_stitch5 (15 matches) and bingge_stitch10 (33 matches) only: bingge_1clip,
bingge_lowpitch5, m04_median1, m04_median5 had 0-2 matches -- their reference vocab is too small
to ever fully cover another already-recorded sentence, so this method doesn't work for them
(reported to user, confirmed to drop rather than force it).

Writes plan_exp1_gt.json (for gen_higgs.py) and pairs_exp1_gt.json (transcript -> real_path/
real_dur, for scoring against ground truth after generation).
"""
import csv
import hashlib
import json
import os
import re

GEN = "/scratch/pa2753/gen_runs"
REFS_JSON = f"{GEN}/_refs/refs.json"
MODEL = "bosonai/higgs-audio-v2-generation-3B-base"
SEED1 = 260619825
DEFAULT = {"temperature": 1.0, "top_k": 50, "top_p": 0.95, "max_new_tokens": 2048,
           "ras_win_len": 7, "ras_win_max_num_repeat": 2}
SYSTEM = "Generate audio following instruction"

CONDITIONS = {
    "bingge_stitch5": "stitch5",
    "bingge_stitch10": "stitch10",
}


def stable_id(*parts: str, length: int = 16) -> str:
    h = hashlib.sha1()
    for part in parts:
        h.update(part.encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()[:length]


def words(text):
    return set(re.sub(r"[^a-z' ]+", " ", text.lower()).split())


def real_dur(path):
    import soundfile as sf
    info = sf.info(path)
    return info.frames / info.samplerate


def main():
    refs = json.load(open(REFS_JSON))
    bingge_pairs = json.load(open("/scratch/pa2753/tts_eval/pairs_patient_base.json"))
    bingge_pool = {r["transcript"]: r["real_path"] for r in bingge_pairs}

    units = []
    gt_pairs = []
    for cond, ref_key in CONDITIONS.items():
        ref = refs[ref_key]
        ref_vocab = words(ref["transcript"])
        matches = []
        for sent, real_path in bingge_pool.items():
            sw = words(sent)
            if sw and sw.issubset(ref_vocab) and sent.strip().lower() not in ref["transcript"].lower():
                matches.append((sent, real_path))

        root = f"{GEN}/EXP1GT_{cond}"
        os.makedirs(f"{root}/manifests", exist_ok=True)
        prompts = []
        for sent, real_path in matches:
            pid = stable_id("exp1gt", cond, sent, length=12)
            prompts.append({"prompt_id": pid, "text": sent})
            gt_pairs.append({"condition": cond, "prompt_id": pid, "transcript": sent,
                              "real_path": real_path, "real_dur": real_dur(real_path)})

        units.append({
            "name": f"EXP1GT_{cond}", "variant": f"EXP1GT_{cond}", "out_root": root, "speaker": "bingge",
            "ref_wav": ref["audio_path"], "ref_text": ref["transcript"],
            "ref_count": len(ref["source_audio_paths"]), "params": dict(DEFAULT),
            "system_prompt": SYSTEM, "seed_base": SEED1, "prompts": prompts,
        })

    json.dump({"model_path": MODEL, "units": units}, open(f"{GEN}/plan_exp1_gt.json", "w"), indent=1)
    json.dump(gt_pairs, open("/scratch/pa2753/tts_eval/pairs_exp1_gt.json", "w"), indent=1)

    total = sum(len(u["prompts"]) for u in units)
    print(f"{len(units)} conditions, {total} clips total", flush=True)
    for u in units:
        print(f"  {u['variant']:22s} {len(u['prompts'])} sentences  ref={u['ref_text'][:50]!r}", flush=True)


if __name__ == "__main__":
    main()

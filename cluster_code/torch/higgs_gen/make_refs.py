"""Build the reference clips for the generation experiments (patient bingge).

Four references, all written under /scratch/pa2753/gen_runs/_refs/:

  stitch5, stitch10   copies of the references the existing runs used (READ from th3482's run
                      folders, written to ours), so the new runs differ from the old ones only
                      in the text being synthesised.
  median1             the single real train clip whose pitch and pace are closest to the
                      patient's own medians.
  median5             the 5 such clips, stitched with the same recipe as the package's stitch5
                      (0.3 s silence, 24 kHz, peak 0.98).

Why: the evaluation found that synthetic pitch and average pace follow the reference clip, and
that the references used so far were unrepresentative (baseline reference: 163 Hz and 0.93 words/s
against the patient's 152 Hz and 1.19). "Closest to the median" is chosen on the measurements
already made by prosody_metrics_v2 (out_v2/patient_base), never on how the clone sounds.

Only reads /scratch/th3482; writes /scratch/pa2753.
"""
from __future__ import annotations

import csv
import json
import os
import shutil

import numpy as np

TH = "/scratch/th3482/TORGO/runs"
BASE = f"{TH}/patient_higgs_whisper_20260702_072656"
STITCH_RUNS = {
    "stitch5": f"{TH}/patient_higgs_whisper_paperstyle_stitch5_20260709_074502",
    "stitch10": f"{TH}/patient_higgs_whisper_paperstyle_stitch10_20260709_074502",
}
PROSODY = "/scratch/pa2753/tts_eval/out_v2/patient_base/per_utterance.csv"
OUT = "/scratch/pa2753/gen_runs/_refs"

MATCH_FEATURES = ["f0_mean_hz", "articulation_rate_wps", "f0_std_semitones"]
MIN_SEC, MAX_SEC = 4.0, 12.0
SILENCE_SEC, SR, FINAL_PEAK = 0.3, 24000, 0.98
MAX_STITCH_SOURCE_SEC = 45.0
MIN_RMS, MAX_PEAK = 0.0003, 0.9995


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def stitch(paths: list[str], out_path: str) -> dict:
    import librosa
    import soundfile as sf

    silence = np.zeros(int(round(SR * SILENCE_SEC)), dtype=np.float32)
    chunks = []
    for i, p in enumerate(paths):
        wav, _ = librosa.load(p, sr=SR, mono=True)
        chunks.append(wav.astype(np.float32))
        if i != len(paths) - 1:
            chunks.append(silence)
    y = np.concatenate(chunks)
    peak = float(np.max(np.abs(y)))
    if peak > FINAL_PEAK:
        y = y * (FINAL_PEAK / peak)
    sf.write(out_path, y, SR)
    return {"duration_sec": len(y) / SR}


def qc(path: str) -> tuple[bool, float, float]:
    import soundfile as sf

    a, _ = sf.read(path, always_2d=False)
    if a.ndim > 1:
        a = a.mean(axis=1)
    rms = float(np.sqrt(np.mean(a.astype("float64") ** 2)))
    peak = float(np.max(np.abs(a)))
    return rms >= MIN_RMS and peak < MAX_PEAK, rms, peak


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    info: dict[str, dict] = {}

    # 1. the existing stitched references (read from th3482, written here)
    for name, run in STITCH_RUNS.items():
        ref = next(csv.DictReader(open(f"{run}/manifests/references.csv")))
        dst = f"{OUT}/{name}.wav"
        shutil.copyfile(ref["audio_path"], dst)
        info[name] = {"audio_path": dst, "transcript": ref["transcript"],
                      "source_audio_paths": ref["stitched_source_audio_paths"].split("|"),
                      "duration_sec": float(ref["duration_sec"]), "origin": ref["audio_path"]}

    # 2. median-matched references, from real TRAIN clips and their measured features
    real = {r["audio_path"]: r for r in csv.DictReader(open(f"{BASE}/manifests/real_manifest.csv"))
            if r["split"] == "train"}
    pros = {r["audio_path"]: r for r in csv.DictReader(open(PROSODY)) if r["group"] == "real" and not r["error"]}
    rows = [(p, real[p], pros[p]) for p in real if p in pros]
    feats = np.array([[_f(pr[k]) for k in MATCH_FEATURES] for _, _, pr in rows])
    med = np.nanmedian(feats, axis=0)
    mad = 1.4826 * np.nanmedian(np.abs(feats - med), axis=0)
    print("patient train medians:", dict(zip(MATCH_FEATURES, med.round(3))), " n =", len(rows), flush=True)

    cands = []
    for (p, r, pr), f in zip(rows, feats):
        dur = float(r["duration_sec"])
        if not (MIN_SEC <= dur <= MAX_SEC) or not np.all(np.isfinite(f)):
            continue
        ok, rms, peak = qc(p)
        if not ok:
            continue
        dist = float(np.sqrt(np.sum(((f - med) / mad) ** 2)))
        cands.append({"dist": dist, "audio_path": p, "transcript": r["transcript"],
                      "norm": r["norm_transcript"], "duration_sec": dur, "utt_id": r["utt_id"],
                      **{k: float(v) for k, v in zip(MATCH_FEATURES, f)}})
    cands.sort(key=lambda c: c["dist"])
    print("QC-passing candidates:", len(cands), flush=True)

    seen, picked = set(), []
    for c in cands:
        if c["norm"] in seen:
            continue
        seen.add(c["norm"])
        picked.append(c)
    one = picked[0]
    shutil.copyfile(one["audio_path"], f"{OUT}/median1_src.wav")
    # median1 is written as 24 kHz mono like the stitched ones, for a like-for-like reference
    stitch([one["audio_path"]], f"{OUT}/median1.wav")
    info["median1"] = {"audio_path": f"{OUT}/median1.wav", "transcript": one["transcript"],
                       "source_audio_paths": [one["audio_path"]], "features": {k: one[k] for k in MATCH_FEATURES},
                       "duration_sec": one["duration_sec"]}

    five, total = [], 0.0
    for c in picked:
        if len(five) == 5:
            break
        if total + c["duration_sec"] <= MAX_STITCH_SOURCE_SEC:
            five.append(c)
            total += c["duration_sec"]
    st = stitch([c["audio_path"] for c in five], f"{OUT}/median5.wav")
    info["median5"] = {"audio_path": f"{OUT}/median5.wav",
                       "transcript": " ".join(c["transcript"].strip() for c in five),
                       "source_audio_paths": [c["audio_path"] for c in five],
                       "features": {k: float(np.mean([c[k] for c in five])) for k in MATCH_FEATURES},
                       "duration_sec": st["duration_sec"]}

    info["_patient_train_median"] = dict(zip(MATCH_FEATURES, [float(x) for x in med]))
    json.dump(info, open(f"{OUT}/refs.json", "w"), indent=2)
    for k, v in info.items():
        if k.startswith("_"):
            continue
        print(f"{k:9s} {v['duration_sec']:6.1f}s  {len(v['source_audio_paths'])} clip(s)  "
              f"{v.get('features', '')}", flush=True)


if __name__ == "__main__":
    main()

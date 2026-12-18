"""Generic version of make_refs.py's median-matching, for a TORGO speaker instead of the patient.

Builds <speaker>_median1 and <speaker>_median5 under /scratch/pa2753/gen_runs/_refs/, using that
speaker's own real training clips and the prosody features already computed for the zero-shot
TORGO evaluation (out_v2/torgo_zeroshot/per_utterance.csv), so this reuses existing measurements
rather than recomputing pitch/pace.

    python make_refs_speaker.py M04

Only reads /scratch/th3482; writes /scratch/pa2753.
"""
from __future__ import annotations

import csv
import json
import sys

import numpy as np

import make_refs as mr

TORGO_RUN = "/scratch/th3482/TORGO/runs/torgo_higgs_whisper_20260702_021056"
PROSODY = "/scratch/pa2753/tts_eval/out_v2/torgo_zeroshot/per_utterance.csv"


def main() -> None:
    speaker = sys.argv[1]
    real = {r["audio_path"]: r for r in csv.DictReader(open(f"{TORGO_RUN}/manifests/real_manifest.csv"))
            if r["speaker"] == speaker and r["split"] == "train"}
    pros = {r["audio_path"]: r for r in csv.DictReader(open(PROSODY))
            if r["group"] == "real" and r["speaker"] == speaker and not r["error"]}
    rows = [(p, real[p], pros[p]) for p in real if p in pros]
    feats = np.array([[mr._f(pr[k]) for k in mr.MATCH_FEATURES] for _, _, pr in rows])
    med = np.nanmedian(feats, axis=0)
    mad = 1.4826 * np.nanmedian(np.abs(feats - med), axis=0)
    mad[mad == 0] = 1.0
    print(f"{speaker} train medians:", dict(zip(mr.MATCH_FEATURES, med.round(3))), " n =", len(rows), flush=True)

    cands = []
    for (p, r, pr), f in zip(rows, feats):
        dur = float(r["duration_sec"])
        if not (mr.MIN_SEC <= dur <= mr.MAX_SEC) or not np.all(np.isfinite(f)):
            continue
        ok, rms, peak = mr.qc(p)
        if not ok:
            continue
        dist = float(np.sqrt(np.sum(((f - med) / mad) ** 2)))
        cands.append({"dist": dist, "audio_path": p, "transcript": r["transcript"], "norm": r["norm_transcript"],
                      "duration_sec": dur, **{k: float(v) for k, v in zip(mr.MATCH_FEATURES, f)}})
    cands.sort(key=lambda c: c["dist"])
    print("QC-passing candidates:", len(cands), flush=True)
    if not cands:
        raise RuntimeError(f"no QC-passing candidates for {speaker} (duration {mr.MIN_SEC}-{mr.MAX_SEC}s)")

    seen, picked = set(), []
    for c in cands:
        if c["norm"] in seen:
            continue
        seen.add(c["norm"])
        picked.append(c)

    info = json.load(open(f"{mr.OUT}/refs.json"))
    one = picked[0]
    mr.stitch([one["audio_path"]], f"{mr.OUT}/{speaker}_median1.wav")
    info[f"{speaker}_median1"] = {"audio_path": f"{mr.OUT}/{speaker}_median1.wav", "transcript": one["transcript"],
                                  "source_audio_paths": [one["audio_path"]],
                                  "features": {k: one[k] for k in mr.MATCH_FEATURES}, "duration_sec": one["duration_sec"]}

    five, total = [], 0.0
    for c in picked:
        if len(five) == 5:
            break
        if total + c["duration_sec"] <= mr.MAX_STITCH_SOURCE_SEC:
            five.append(c)
            total += c["duration_sec"]
    st = mr.stitch([c["audio_path"] for c in five], f"{mr.OUT}/{speaker}_median5.wav")
    info[f"{speaker}_median5"] = {"audio_path": f"{mr.OUT}/{speaker}_median5.wav",
                                  "transcript": " ".join(c["transcript"].strip() for c in five),
                                  "source_audio_paths": [c["audio_path"] for c in five],
                                  "features": {k: float(np.mean([c[k] for c in five])) for k in mr.MATCH_FEATURES},
                                  "duration_sec": st["duration_sec"]}
    json.dump(info, open(f"{mr.OUT}/refs.json", "w"), indent=2)
    for suf in ("median1", "median5"):
        v = info[f"{speaker}_{suf}"]
        print(f"{speaker}_{suf:8s} {v['duration_sec']:6.1f}s  {len(v['source_audio_paths'])} clip(s)  {v['features']}", flush=True)


if __name__ == "__main__":
    main()

"""Build a reference clip deliberately LOW in pitch, to test the "+10 Hz offset" hypothesis from
make_refs.py: every reference tried so far (baseline 163 Hz, stitch5 ~166 Hz, median1 150 Hz)
produced synthetic speech pitched about 8-15 Hz above itself. If the offset is additive, a
reference near the patient's median minus 12 Hz should land the clone near her actual median.

Chooses a genuinely low-pitched REAL clip (never a pitch-shifted one — shifting would also move
formants and confound "lower pitch" with "processed audio"), otherwise matched to the median on
pace and pitch variability so this isolates pitch, not pace. Two variants:

  lowpitch1   single real clip closest to (median_f0 - 12 Hz, median pace, median f0_std)
  lowpitch5   5 such clips stitched (same recipe as make_refs.py's median5)

Only reads /scratch/th3482; writes /scratch/pa2753.
"""
from __future__ import annotations

import json

import numpy as np

import make_refs as mr

TARGET_OFFSET_HZ = -12.0


def main() -> None:
    real = {r["audio_path"]: r for r in __import__("csv").DictReader(open(f"{mr.BASE}/manifests/real_manifest.csv"))
            if r["split"] == "train"}
    pros = {r["audio_path"]: r for r in __import__("csv").DictReader(open(mr.PROSODY))
            if r["group"] == "real" and not r["error"]}
    rows = [(p, real[p], pros[p]) for p in real if p in pros]
    feats = np.array([[mr._f(pr[k]) for k in mr.MATCH_FEATURES] for _, _, pr in rows])
    med = np.nanmedian(feats, axis=0)
    mad = 1.4826 * np.nanmedian(np.abs(feats - med), axis=0)
    target = med.copy()
    target[0] += TARGET_OFFSET_HZ  # f0_mean_hz is MATCH_FEATURES[0]
    print("patient median:", dict(zip(mr.MATCH_FEATURES, med.round(3))), flush=True)
    print("low-pitch target:", dict(zip(mr.MATCH_FEATURES, target.round(3))), flush=True)

    cands = []
    for (p, r, pr), f in zip(rows, feats):
        dur = float(r["duration_sec"])
        if not (mr.MIN_SEC <= dur <= mr.MAX_SEC) or not np.all(np.isfinite(f)):
            continue
        ok, rms, peak = mr.qc(p)
        if not ok:
            continue
        dist = float(np.sqrt(np.sum(((f - target) / mad) ** 2)))
        cands.append({"dist": dist, "audio_path": p, "transcript": r["transcript"], "norm": r["norm_transcript"],
                      "duration_sec": dur, **{k: float(v) for k, v in zip(mr.MATCH_FEATURES, f)}})
    cands.sort(key=lambda c: c["dist"])
    print("QC-passing candidates:", len(cands), flush=True)
    print("lowest-pitch candidates (top 8 by target-distance):", flush=True)
    for c in cands[:8]:
        print(f"  f0={c['f0_mean_hz']:.1f}  artic={c['articulation_rate_wps']:.2f}  dur={c['duration_sec']:.1f}  {c['transcript'][:40]}", flush=True)

    seen, picked = set(), []
    for c in cands:
        if c["norm"] in seen:
            continue
        seen.add(c["norm"])
        picked.append(c)

    info = json.load(open(f"{mr.OUT}/refs.json"))
    one = picked[0]
    mr.stitch([one["audio_path"]], f"{mr.OUT}/lowpitch1.wav")
    info["lowpitch1"] = {"audio_path": f"{mr.OUT}/lowpitch1.wav", "transcript": one["transcript"],
                        "source_audio_paths": [one["audio_path"]],
                        "features": {k: one[k] for k in mr.MATCH_FEATURES}, "duration_sec": one["duration_sec"]}

    five, total = [], 0.0
    for c in picked:
        if len(five) == 5:
            break
        if total + c["duration_sec"] <= mr.MAX_STITCH_SOURCE_SEC:
            five.append(c)
            total += c["duration_sec"]
    st = mr.stitch([c["audio_path"] for c in five], f"{mr.OUT}/lowpitch5.wav")
    info["lowpitch5"] = {"audio_path": f"{mr.OUT}/lowpitch5.wav",
                         "transcript": " ".join(c["transcript"].strip() for c in five),
                         "source_audio_paths": [c["audio_path"] for c in five],
                         "features": {k: float(np.mean([c[k] for c in five])) for k in mr.MATCH_FEATURES},
                         "duration_sec": st["duration_sec"]}
    info["_lowpitch_target"] = dict(zip(mr.MATCH_FEATURES, [float(x) for x in target]))
    json.dump(info, open(f"{mr.OUT}/refs.json", "w"), indent=2)
    for k in ("lowpitch1", "lowpitch5"):
        v = info[k]
        print(f"{k:10s} {v['duration_sec']:6.1f}s  {len(v['source_audio_paths'])} clip(s)  {v['features']}", flush=True)


if __name__ == "__main__":
    main()

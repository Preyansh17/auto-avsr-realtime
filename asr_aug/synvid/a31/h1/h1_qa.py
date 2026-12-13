"""PLAN 7.31.3 H1 QA (frozen): the hh pools must look handheld. Per pool, median over clips of jitter, drift and roll SD (handheld.py
definitions, from the new devcrop landmarks) must each fall inside the in-home test clips' p10-p90 (a31/handheld/handheld.json).
Also reports the same for the source C2 pools. Exit 3 if either hh pool fails (no training). usage: h1_qa.py"""
import json, sys
import numpy as np
SV = "/scratch/pa2753/synvid"; jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
ref = json.load(open(f"{SV}/a31/handheld/handheld.json"))["groups"]["in-home test (193)"]


def st(f):
    z = np.load(f, allow_pickle=True); ok = ~z["missing"].astype(bool); P = z["points"][ok].astype(np.float64)
    if len(P) < 15: return None
    w = np.median(np.linalg.norm(P[:, 14] - P[:, 8], axis=1)); c = P[:, 8:28].mean(1) / w
    step = np.linalg.norm(np.diff(c, axis=0), axis=1); sm = np.stack([np.convolve(c[:, i], np.ones(12) / 12, mode="valid") for i in (0, 1)], 1)
    ang = np.degrees(np.arctan2(P[:, 14, 1] - P[:, 8, 1], P[:, 14, 0] - P[:, 8, 0]))
    return dict(jitter=float(np.median(step)), drift=float(np.linalg.norm(sm.std(0))), roll_sd=float(ang.std()))


rep, fail = {}, False
for name in ("x1200_v7h1", "x1200_v7h2", "x1200_v7h1_hh", "x1200_v7h2_hh"):
    xs = [s for s in (st(r["video_path"]) for r in jl(f"{SV}/a25/man/{name}.jsonl")) if s]
    med = {k: float(np.median([x[k] for x in xs])) for k in ("jitter", "drift", "roll_sd")}
    ok = {k: ref[k]["p10"] <= v <= ref[k]["p90"] for k, v in med.items()}
    rep[name] = dict(n=len(xs), median=med, in_band=ok)
    if name.endswith("_hh") and not all(ok.values()): fail = True
rep["inhome_band"] = {k: [ref[k]["p10"], ref[k]["med"], ref[k]["p90"]] for k in ("jitter", "drift", "roll_sd")}
json.dump(rep, open(f"{SV}/a31/h1/qa.json", "w"), indent=1); print(json.dumps(rep, indent=1))
if fail: print("H1 QA STOP: an hh pool is outside the in-home band"); sys.exit(3)

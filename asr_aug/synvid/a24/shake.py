"""A24: camera / head shake per recording source (MacBook s3, s3ov vs iPhone v34, real), from the devcrop landmarks of
every pool clip (t2m2/crops/npz). CPU, usr2 env. Per clip, mouth centre = mean of landmarks 8..27 (as s3.raw_roi), in
units of mouth width (landmark 14 - 8), frames with a face only:
  jitter  median |frame-to-frame step| of the mouth centre      (fast shake; mouth widths per frame)
  jit90   90th pct of that step                                 (occasional jolts)
  drift   std of the 0.5 s moving-average centre over the clip  (slow wandering of head / phone)
  roll    std of the mouth-line angle (deg)                      (tilting)
Also from the real reference: median over clips of these by source. Output a24/shake/summary.md.
usage: shake.py"""
import json, os
from statistics import median
import numpy as np

SV = "/scratch/pa2753/synvid"; O = f"{SV}/a24/shake"; os.makedirs(O, exist_ok=True)
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
DEV = {"s3": "MacBook", "s3ov": "MacBook", "v34": "iPhone", "real": "iPhone 15 Pro"}
res = {}
for p in jl(f"{SV}/t2m2/pool/pool.jsonl"):
    if "drop" in p:
        continue
    f = f"{SV}/t2m2/crops/npz/{p['id']}.npz"
    if not os.path.exists(f):
        continue
    z = np.load(f, allow_pickle=True); ok = ~z["missing"].astype(bool); pts = z["points"][ok].astype(np.float64)
    if len(pts) < 15:
        continue
    c = pts[:, 8:28].mean(1); w = np.median(np.linalg.norm(pts[:, 14] - pts[:, 8], axis=1))
    c = c / w; step = np.linalg.norm(np.diff(c, axis=0), axis=1)
    k = 12; sm = np.stack([np.convolve(c[:, i], np.ones(k) / k, mode="valid") for i in (0, 1)], 1)
    ang = np.degrees(np.arctan2(pts[:, 14, 1] - pts[:, 8, 1], pts[:, 14, 0] - pts[:, 8, 0]))
    res.setdefault(p["src"], []).append(dict(jitter=float(np.median(step)), jit90=float(np.percentile(step, 90)),
                                              drift=float(np.linalg.norm(sm.std(0))) if len(sm) > 1 else 0.0, roll=float(ang.std())))
K = ["jitter", "jit90", "drift", "roll"]
L = ["| source | device | clips | jitter (mouth widths/frame) | jit90 | drift (mouth widths) | roll SD (deg) |", "|---|---|---|---|---|---|---|"]
for s in ("s3", "s3ov", "v34", "real"):
    r = res.get(s, [])
    L.append(f"| {s} | {DEV[s]} | {len(r)} | " + " | ".join(f"{median(x[k] for x in r):.4f}" if k != "roll" else f"{median(x[k] for x in r):.2f}" for k in K) + " |")
open(f"{O}/summary.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
json.dump(res, open(f"{O}/shake.json", "w"))

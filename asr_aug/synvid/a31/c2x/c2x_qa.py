"""PLAN 7.31.6 C2X step 2 (copy of a27/c2_qa.py, OUT a31/c2x/frames). Original: PLAN 7.27 C2 step 2 (devcrop env, mediapipe 0.10.21 FaceLandmarker, num_faces 2): QA of the R-rule first frames, frozen
rule: a frame is kept if exactly one face is found in the 768 crop AND its inner-lip centre (mean of landmarks 13 / 14) is
within TOL = 0.06 of the side of the devcrop mouth position in the crop (frames.jsonl mouth_rel). The second clause makes
sure the one face is the patient tracked by devcrop (v2 re-crop of ih_ef9d5481 tracked the patient, not the child).
Stop rule: fewer than 70 % of a fold's built frames kept -> exit 3 (no items, no generation).
Writes a27/frames/qa.jsonl (per clip: faces, dist, keep) and a27/frames/qa.json (counts per fold / date). Counts only.
usage: c2_qa.py"""
import json, sys
from collections import Counter
from pathlib import Path

import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mpp
from mediapipe.tasks.python import vision

SV = Path("/scratch/pa2753/synvid"); OUT = SV / "a31/c2x/frames"; TOL = 0.06; MIN_KEEP = 0.70
TASK = "/scratch/th3482/projects/auto-avsr/deliverables/semg3_phone_v1.8_pa_20261105/code/third_party/usr2_e9e9c94/preprocessing/face_landmarker.task"
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
det = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
    base_options=mpp.BaseOptions(model_asset_path=TASK), num_faces=2, running_mode=vision.RunningMode.IMAGE))

rows = jl(OUT / "frames.jsonl"); qa = []; mrel = {r["take_id"]: r["mouth_rel"] for r in rows if "png" in r}
for r in rows:
    if "png" not in r: continue
    f = det.detect(mp.Image.create_from_file(r["png"])).face_landmarks; n = len(f)
    dist = None
    if n >= 1:
        lx, ly = (f[0][13].x + f[0][14].x) / 2, (f[0][13].y + f[0][14].y) / 2
        dist = float(np.hypot(lx - r["mouth_rel"][0], ly - r["mouth_rel"][1]))
    qa.append(dict(take_id=r["take_id"], fold=r["fold"], date=r["date"], faces=n, dist=None if dist is None else round(dist, 4),
                   keep=bool(n == 1 and dist is not None and dist <= TOL)))
(OUT / "qa.jsonl").write_text("".join(json.dumps(q) + "\n" for q in qa))
rep = dict(tol=TOL, min_keep=MIN_KEEP, folds={}, stop=False)
for fo in (1, 2):
    q = [x for x in qa if x["fold"] == fo]; k = [x for x in q if x["keep"]]; d = [x["dist"] for x in q if x["dist"] is not None]
    rep["folds"][fo] = dict(built=len(q), kept=len(k), keep_frac=round(len(k) / max(1, len(q)), 3),
                            faces=dict(sorted(Counter(x["faces"] for x in q).items())), dist_median=round(float(np.median(d)), 4) if d else None,
                            dist_over_tol=sum(x["dist"] is not None and x["dist"] > TOL for x in q),
                            kept_per_date=dict(sorted(Counter(x["date"] for x in k).items())),
                            kept_mouth_y_over_085=sum(mrel[x["take_id"]][1] > 0.85 for x in k))  # descriptive: chin may be cut
    rep["stop"] |= len(k) < MIN_KEEP * len(q)
(OUT / "qa.json").write_text(json.dumps(rep, indent=1) + "\n"); print(json.dumps(rep))
if rep["stop"]:
    print("C2X QA STOP: a fold kept < 70 % of its frames"); sys.exit(3)

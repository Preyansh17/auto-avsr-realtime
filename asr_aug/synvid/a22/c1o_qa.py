"""PLAN 7.25 C1O step 3 (devcrop env, mediapipe 0.10.21 FaceLandmarker, num_faces 2): QA + selection of the O-arm
frames, frozen rule: a candidate passes if exactly one face is found, its inner-lip centre (mean of landmarks 13 / 14) is
within 0.02 of the side of the same point found on the real frame 0 mapped into the square, and the generated region is
not blank (mean > 5 and SD > 3 over the pixels outside the camera frame). First passing candidate (j order) is used; none ->
candidate 0, flagged. Writes a22/c1o/items_{h,c}_O/ (gate.sbatch items dir) and a22/c1o/qa.json (counts only).
Descriptive: same detector on the R-arm frames and on the C1 frames (faces found, lip centre position).
usage: c1o_qa.py"""
import json, shutil
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mpp
from mediapipe.tasks.python import vision

SV = Path("/scratch/pa2753/synvid"); O = SV / "a22/c1o"; C1 = SV / "a22/c1"; NC = 3; TOL = 0.02
TASK = "/scratch/th3482/projects/auto-avsr/deliverables/semg3_phone_v1.8_pa_20261105/code/third_party/usr2_e9e9c94/preprocessing/face_landmarker.task"
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
det = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
    base_options=mpp.BaseOptions(model_asset_path=TASK), num_faces=2, running_mode=vision.RunningMode.IMAGE))


def lips(path):
    """(number of faces, lip centre in normalised image coords of the first face or None)."""
    r = det.detect(mp.Image.create_from_file(str(path))); f = r.face_landmarks
    if not f: return 0, None
    return len(f), ((f[0][13].x + f[0][14].x) / 2, (f[0][13].y + f[0][14].y) / 2)


rep = dict(tol=TOL, sets={})
for st in ("h", "c"):
    Wk = O / f"work_{st}"; D = O / f"items_{st}_O"; (D / "frames").mkdir(parents=True, exist_ok=True)
    geom = {g["sid"]: g for g in jl(Wk / "geom.jsonl")}; items = jl(C1 / f"items_{st}/items.jsonl")
    out, qa = [], []
    for it in items:
        sid = it["sid"]; g = geom[sid]
        n0, l0 = lips(Wk / f"{sid}_src.png")
        exp = None if l0 is None else ((l0[0] * g["W"] - g["x0"]) / g["side"], (l0[1] * g["H"] - g["y0"]) / g["side"])
        outside = cv2.resize(cv2.imread(str(Wk / f"{sid}_valid.png"), 0), (768, 768), interpolation=cv2.INTER_NEAREST) == 0
        cands, chosen = [], None
        for j in range(NC):
            p = Wk / f"{sid}_cand{j}.png"; im = cv2.imread(str(p)); n, l = lips(p)
            px = im[outside].astype(np.float64) if outside.any() else None
            blank = bool(px is not None and (px.mean() <= 5 or px.std() <= 3))
            dist = None if (l is None or exp is None) else float(np.hypot(l[0] - exp[0], l[1] - exp[1]))
            ok = n == 1 and not blank and (dist is not None and dist <= TOL)
            cands.append(dict(j=j, faces=n, dist=None if dist is None else round(dist, 4), blank=blank, ok=ok))
            if ok and chosen is None: chosen = j
        flagged = chosen is None; use = 0 if flagged else chosen
        shutil.copyfile(Wk / f"{sid}_cand{use}.png", D / "frames" / f"{sid}.png")
        r = dict(it); r.update(first_frame=str(D / "frames" / f"{sid}.png"), c1o_arm="O", box=[g["x0"], g["y0"], g["side"]],
                              mouth_xy=g["mouth_xy"], outside=g["outside"], face_ratio=1.0, geo_frame=g["geo_frame"],
                              qa=dict(chosen=use, flagged=flagged, src_faces=n0, cands=cands))
        out.append(r); qa.append(r["qa"])
    (D / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out))
    prep = json.load(open(C1 / f"items_{st}/prep.json"))
    (D / "prep.json").write_text(json.dumps(dict(prep, c1o_arm="O", crop="side = 768 / (K_mac x scale) unclamped, mouth at the C4 "
                                                 "median position; outside the camera frame = SDXL inpainting 0.1 (PLAN 7.25)"), indent=1) + "\n")
    desc = {}
    for arm, frames in (("R", O / f"items_{st}_R/frames"), ("C1", C1 / f"items_{st}/frames")):
        res = [lips(frames / f"{it['sid']}.png") for it in items]
        ys = [l[1] for n, l in res if l is not None]
        desc[arm] = dict(one_face=sum(n == 1 for n, _ in res), no_face=sum(n == 0 for n, _ in res),
                         lip_y_median=round(float(np.median(ys)), 3) if ys else None, lip_y_gt_0_9=sum(y > 0.9 for y in ys))
    ys = [c["dist"] for q in qa for c in q["cands"][:1] if c["dist"] is not None]
    rep["sets"][st] = dict(n=len(out), flagged=sum(q["flagged"] for q in qa), chosen_j={j: sum(q["chosen"] == j and not q["flagged"] for q in qa) for j in range(NC)},
                           src_no_face=sum(q["src_faces"] == 0 for q in qa), cand0_dist_median=round(float(np.median(ys)), 4) if ys else None,
                           blank_cands=sum(c["blank"] for q in qa for c in q["cands"]), multi_face_cands=sum(c["faces"] > 1 for q in qa for c in q["cands"]),
                           descriptive=desc)
rep["flagged_total"] = sum(v["flagged"] for v in rep["sets"].values()); rep["qa_caveat"] = rep["flagged_total"] > 7
(O / "qa.json").write_text(json.dumps(rep, indent=1) + "\n"); print(json.dumps(rep, indent=1))

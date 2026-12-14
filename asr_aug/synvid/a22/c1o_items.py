"""PLAN 7.25 C1O step 1 (CPU work, run inside c1o.sbatch): geometry for the two C1O arms, from the C1 items (same template
clip and frame 0 per sentence). The mouth is the devcrop box centre mapped back to the camera frame,
inv(M) . (C - t) with C = npz["center"] (the C1 rule used (48, 48) instead of C).
  target   = median mouth position of the 70 MacBook (C4) first frames inside their crop boxes, same mouth rule
  s*       = 768 / (K_mac x scale)        (V6 face-size rule, K_mac from a22/c1/prep.json)
  R arm    : side min(W, H, s*), square clamped inside the camera frame, as close to the target as the frame allows,
             LANCZOS to 768 -> a22/c1o/items_{h,c}_R/ (gate.sbatch items dir, final)
  O arm    : square of side s* with the mouth exactly at the target; camera pixels warped to a 1024 canvas (edge replicate +
             blur outside the frame as the initial fill), valid-pixel mask -> a22/c1o/work_{h,c}/ (+ geom.jsonl) for
             c1o_outpaint.py; raw frame 0 kept as <sid>_src.png for the QA reference.
usage: c1o_items.py   (latentsync env: numpy, PIL, cv2)"""
import json, subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

SV = Path("/scratch/pa2753/synvid"); FFMPEG = str(SV / "envs/latentsync/bin/ffmpeg"); SIDE = 768; CAN = 1024
HOME = "/scratch/th3482/Dysarthric_ASR/data/patients/splits/semg3_rcv_20261109_v1/roles/dc_home_all.jsonl"
BASE = {"h": SV / "a21/gate", "c": SV / "a24/conf/gate"}; C1 = SV / "a22/c1"; O = SV / "a22/c1o"
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]


def geo(npz):
    """(scale, mouth_x, mouth_y, W, H, frame index) from the first detected frame of a devcrop npz."""
    d = np.load(npz, allow_pickle=True); miss = d["missing"].astype(bool)
    i = int(np.nonzero(~miss)[0][0]); m = d["matrix"][i].astype(np.float64); c = d["center"][i].astype(np.float64)
    mx, my = np.linalg.solve(m[:, :2], c - m[:, 2])
    return float(np.sqrt(abs(np.linalg.det(m[:, :2])))), float(mx), float(my), int(d["width"]), int(d["height"]), i


rel = []
for st, d in BASE.items():
    for b in jl(d / "items.jsonl"):
        sc, mx, my, W, H, _ = geo(SV / f"t2m2/crops/npz/{b['template']}.npz"); x0, y0, s = b["box"]
        rel.append(((mx - x0) / s, (my - y0) / s))
TX, TY = (float(v) for v in np.median(np.array(rel), 0))
K_mac = json.load(open(C1 / "prep.json"))["K_mac"]
home = {r["take_id"]: r for r in jl(HOME)}
rep = dict(target=[round(TX, 4), round(TY, 4)], K_mac=K_mac, macbook_rel_range=[np.min(rel, 0).round(3).tolist(), np.max(rel, 0).round(3).tolist()],
           sets={})
for st in ("h", "c"):
    items = jl(C1 / f"items_{st}/items.jsonl"); prep = json.load(open(C1 / f"items_{st}/prep.json"))
    R = O / f"items_{st}_R"; Wk = O / f"work_{st}"; (R / "frames").mkdir(parents=True, exist_ok=True); Wk.mkdir(parents=True, exist_ok=True)
    outR, geom, nz = [], [], 0
    for it in items:
        t = home[it["template"].split(":", 1)[1]]; sc, mx, my, W0, H0, fi = geo(t["video_path"]); nz += fi != 0
        src = Wk / f"{it['sid']}_src.png"
        if not src.exists():
            subprocess.run([FFMPEG, "-loglevel", "error", "-y", "-i", t["source_video"], "-frames:v", "1", str(src)], check=True)
        im = Image.open(src).convert("RGB"); W, H = im.size; assert (W, H) == (W0, H0), (it["sid"], W, H, W0, H0)
        assert list(it["src_size"]) == [W, H], it["sid"]
        ss = SIDE / (K_mac * sc)
        # R: clamped side, clamped square
        s = int(round(min(W, H, ss)))
        x0 = int(round(min(max(mx - TX * s, 0), W - s))); y0 = int(round(min(max(my - TY * s, 0), H - s)))
        im.crop((x0, y0, x0 + s, y0 + s)).resize((SIDE, SIDE), Image.LANCZOS).save(R / "frames" / f"{it['sid']}.png")
        r = dict(it); r.update(first_frame=str(R / "frames" / f"{it['sid']}.png"), c1o_arm="R", box=[x0, y0, s],
                              mouth_xy=[round(mx, 1), round(my, 1)], mouth_rel=[round((mx - x0) / s, 4), round((my - y0) / s, 4)],
                              face_ratio=round(SIDE / (s * sc) / K_mac, 3), geo_frame=fi)
        outR.append(r)
        # O: unclamped side s*, mouth at the target; canvas 1024
        ox, oy = mx - TX * ss, my - TY * ss; f = CAN / ss
        # antialiased resize to the canvas scale first (cv2.warpAffine has no INTER_AREA), then a near-pure translation
        a = np.asarray(im)[:, :, ::-1]; w2, h2 = max(1, int(round(W * f))), max(1, int(round(H * f)))
        a = cv2.resize(a, (w2, h2), interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LANCZOS4)
        A = np.array([[f * W / w2, 0, -ox * f], [0, f * H / h2, -oy * f]], np.float64)
        canvas = cv2.warpAffine(a, A, (CAN, CAN), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        valid = cv2.warpAffine(np.full((h2, w2), 255, np.uint8), A, (CAN, CAN), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        blur = cv2.GaussianBlur(canvas, (0, 0), 25); canvas = np.where(valid[..., None] > 0, canvas, blur)
        cv2.imwrite(str(Wk / f"{it['sid']}_canvas.png"), canvas); cv2.imwrite(str(Wk / f"{it['sid']}_valid.png"), valid)
        geom.append(dict(sid=it["sid"], side=round(ss, 2), x0=round(ox, 2), y0=round(oy, 2), f=round(f, 5), W=W, H=H,
                         outside=round(1 - float((valid > 0).mean()), 4), mouth_xy=[round(mx, 1), round(my, 1)], face_ratio=1.0, geo_frame=fi))
    (R / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in outR))
    (R / "prep.json").write_text(json.dumps(dict(prep, c1o_arm="R", target=[TX, TY], crop="side = min(W, H, 768 / (K_mac x scale)), "
                                                 "square clamped in frame, mouth as close to the C4 position as the frame allows"), indent=1) + "\n")
    (Wk / "geom.jsonl").write_text("".join(json.dumps(g) + "\n" for g in geom))
    mr = np.array([r["mouth_rel"] for r in outR]); out = np.array([g["outside"] for g in geom])
    rep["sets"][st] = dict(n=len(outR), geo_frame_not_0=nz,
                           R_mouth_rel_median=np.median(mr, 0).round(3).tolist(), R_mouth_y_range=[float(mr[:, 1].min()), float(mr[:, 1].max())],
                           R_face_ratio_median=float(np.median([r["face_ratio"] for r in outR])),
                           O_outside_median=float(np.median(out)), O_outside_range=[float(out.min()), float(out.max())])
(O / "items_prep.json").write_text(json.dumps(rep, indent=1) + "\n"); print(json.dumps(rep, indent=1))

"""PLAN 7.31.6 C2X step 1 (copy of a27/c2_frames.py; changes: OUT a31/c2x/frames, TX = TXF 0.5541 from a26/g1x/items_prep.json
so the mouth lands where the S8c LoRA saw it in training (0.554, 0.61) = the s8cx framing; frame-0 PNGs reused from a27/frames when present).
Original: PLAN 7.27 C2 step 1 (CPU, latentsync env: numpy, PIL, ffmpeg): R-rule first frames from the in-home test clips, one per
clip, grouped by day-fold. Same rule as a22/c1o_items.py (7.25 c4homeR, the arm that read like C4 on B70):
  mouth    = inv(M) . (C - t), C = npz["center"], at the first detected devcrop frame (devcrop_inhome_20261108_v2: v1 hardlinks
             plus the one re-cropped clip ih_ef9d5481...)
  side     = min(W, H, 768 / (K_mac x scale)), K_mac and the target mouth position (TX, TY) read from a22/c1o/items_prep.json
  square   clamped inside the camera frame, mouth as close to (TX, TY) as the frame allows; frame 0 of the source video; LANCZOS
           to 768 -> a27/frames/F<f>/<take_id>.png
Folds (meeting rule, PLAN 7.22.2): F1 = {10-28, 10-29, 11-02}, F2 = {10-30, 10-31, 11-03, 11-04}; dates from a23/cov/covariates.json.
Excluded before QA: clips whose first detected devcrop frame is not frame 0 (frame 0 would carry geometry from a later frame).
Writes a27/frames/frames.jsonl (one row per clip: take_id, date, fold, box, mouth_rel, face_ratio, geo_frame, png or excluded)
and a27/frames/frames_prep.json (counts). Counts only. usage: c2_frames.py"""
import json, subprocess
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

SV = Path("/scratch/pa2753/synvid"); OUT = SV / "a31/c2x/frames"; OLD = SV / "a27/frames"; FFMPEG = str(SV / "envs/latentsync/bin/ffmpeg"); SIDE = 768
HOME = "/scratch/th3482/Dysarthric_ASR/data/patients/splits/semg3_rcv_20261109_v1/roles/dc_home_all.jsonl"
V1 = "/scratch/th3482/Dysarthric_ASR/data/patients/derived/devcrop_inhome_20261108_v1/"
V2 = "/scratch/th3482/Dysarthric_ASR/data/patients/derived/devcrop_inhome_20261108_v2/"
FOLD = {"2026-10-28": 1, "2026-10-29": 1, "2026-11-02": 1, "2026-10-30": 2, "2026-10-31": 2, "2026-11-03": 2, "2026-11-04": 2}
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
prep = json.load(open(SV / "a22/c1o/items_prep.json")); _, TY = prep["target"]; K_mac = prep["K_mac"]
TX = json.load(open(SV / "a26/g1x/items_prep.json"))["TXF"]; assert abs(TX - 0.5541) < 1e-6, TX
cov = json.load(open(SV / "a23/cov/covariates.json"))


def geo(npz):
    d = np.load(npz, allow_pickle=True); miss = d["missing"].astype(bool)
    i = int(np.nonzero(~miss)[0][0]); m = d["matrix"][i].astype(np.float64); c = d["center"][i].astype(np.float64)
    mx, my = np.linalg.solve(m[:, :2], c - m[:, 2])
    return float(np.sqrt(abs(np.linalg.det(m[:, :2])))), float(mx), float(my), int(d["width"]), int(d["height"]), i


home = jl(HOME); assert len(home) == 193
rows = []
for t in sorted(home, key=lambda r: r["take_id"]):
    tid = t["take_id"]; date = cov[tid]["date"]; f = FOLD[date]
    assert t["video_path"].startswith(V1), t["video_path"]; npz = V2 + t["video_path"][len(V1):]
    sc, mx, my, W0, H0, fi = geo(npz); r = dict(take_id=tid, date=date, fold=f, geo_frame=fi)
    if fi != 0:
        rows.append(dict(r, excluded="first detected frame is not frame 0")); continue
    d = OUT / f"F{f}"; d.mkdir(parents=True, exist_ok=True); src = d / f"{tid}_src.png"; png = d / f"{tid}.png"
    old = OLD / f"F{f}" / f"{tid}_src.png"
    if not src.exists() and old.exists():
        src.write_bytes(old.read_bytes())
    if not src.exists():
        subprocess.run([FFMPEG, "-loglevel", "error", "-y", "-i", t["source_video"], "-frames:v", "1", str(src)], check=True)
    im = Image.open(src).convert("RGB"); W, H = im.size; assert (W, H) == (W0, H0), (tid, W, H, W0, H0)
    s = int(round(min(W, H, SIDE / (K_mac * sc))))
    x0 = int(round(min(max(mx - TX * s, 0), W - s))); y0 = int(round(min(max(my - TY * s, 0), H - s)))
    im.crop((x0, y0, x0 + s, y0 + s)).resize((SIDE, SIDE), Image.LANCZOS).save(png)
    rows.append(dict(r, png=str(png), src_png=str(src), src_size=[W, H], box=[x0, y0, s], mouth_xy=[round(mx, 1), round(my, 1)],
                     mouth_rel=[round((mx - x0) / s, 4), round((my - y0) / s, 4)], face_ratio=round(SIDE / (s * sc) / K_mac, 3)))
(OUT / "frames.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
ok = [r for r in rows if "png" in r]; mr = np.array([r["mouth_rel"] for r in ok])
rep = dict(target=[TX, TY], clamped_x=sum(abs(r["mouth_rel"][0] - TX) > 0.01 for r in ok), K_mac=K_mac, clips=len(rows), per_fold={f: dict(clips=sum(r["fold"] == f for r in rows),
           built=sum(r["fold"] == f and "png" in r for r in rows)) for f in (1, 2)},
           per_date=dict(sorted(Counter(r["date"] for r in ok).items())), excluded=sum("excluded" in r for r in rows),
           mouth_rel_median=np.median(mr, 0).round(3).tolist(), mouth_y_range=[float(mr[:, 1].min()), float(mr[:, 1].max())],
           face_ratio_median=float(np.median([r["face_ratio"] for r in ok])))
(OUT / "frames_prep.json").write_text(json.dumps(rep, indent=1) + "\n"); print(json.dumps(rep))

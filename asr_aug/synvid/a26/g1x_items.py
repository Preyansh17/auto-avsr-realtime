"""PLAN 7.26a G1 2x2, x-fixed first frames: the B70 C4 first frames (a21/gate = heldout30, a24/conf/gate = conf40; MacBook
1920x1080, frame 0 of the template clip, square side min(W, H) = 1080, LANCZOS 768) re-cut with ONLY the horizontal box
position changed so the true mouth x (inv(M)(C - t) of the first valid devcrop frame, C = npz["center"]) lands at the S8b
training median TXF; side and y0 are kept from the C4 box (y is already 0.61, the S8c training y). TXF = median over the 359
S8b clips (a24/s8/dataset_iphone.jsonl) of (true mouth x - render box x0) / side, true mouth = median over valid frames (the
s8c_data.py definition; S8c keeps x0, so the target is the same for both LoRAs).
Guard: the C4 box is recomputed from the old (buggy) rule and must equal the item's box (same frame, same geometry).
-> a26/g1x/items_{h,c}/ (items.jsonl, prep.json, frames/) + a26/g1x/items_prep.json (counts and positions only).
usage: g1x_items.py   (latentsync env: numpy, PIL)"""
import glob, json, os, re, subprocess
from pathlib import Path

import numpy as np
from PIL import Image

SV = Path("/scratch/pa2753/synvid"); O = SV / "a26/g1x"; FF = str(SV / "envs/latentsync/bin/ffmpeg"); SIDE = 768
BASE = {"h": SV / "a21/gate", "c": SV / "a24/conf/gate"}
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []
POOL = {x["id"]: x for x in jl(SV / "t2m2/pool/pool.jsonl")}


def geo(npz, first_only):
    d = np.load(npz, allow_pickle=True); ok = np.nonzero(~d["missing"].astype(bool))[0]
    M = d["matrix"][ok].astype(np.float64); C = d["center"][ok].astype(np.float64)
    if first_only: M, C = M[:1], C[:1]
    true = np.median(np.array([np.linalg.solve(m[:, :2], c - m[:, 2]) for m, c in zip(M, C)]), 0)
    bug = np.linalg.solve(M[0][:, :2], np.array([48.0, 48.0]) - M[0][:, 2])
    return true, bug, int(d["width"]), int(d["height"])


# S8b training x target
DS = jl(SV / "a24/s8/dataset_iphone.jsonl"); assert len(DS) == 359, len(DS)
REC = {r["id"]: r for f in sorted(glob.glob(str(SV / "a21/lora/render_*.jsonl"))) + sorted(glob.glob(str(SV / "a24/s8/render_*.jsonl")))
       if re.fullmatch(r"render_\d+\.jsonl", os.path.basename(f)) for r in jl(f) if "video" in r}
xs = []
for r in DS:
    k = os.path.basename(r["video"])[:-4]; o = REC[k]; x0, y0, s = o["box"]
    (mx, my), _, W, H = geo(SV / f"t2m2/crops/npz/{k}.npz", False); xs.append((mx - x0) / s)
TXF = float(np.median(xs))
rep = dict(TXF=round(TXF, 4), s8b_x_p10_p90=np.percentile(xs, [10, 90]).round(3).tolist(), sets={})
for st, B in BASE.items():
    D = O / f"items_{st}"; (D / "frames").mkdir(parents=True, exist_ok=True); out, old_rel, new_rel, clamped = [], [], [], 0
    for it in jl(B / "items.jsonl"):
        t = POOL[it["template"]]; (mx, my), (bx, by), W, H = geo(SV / f"t2m2/crops/npz/{it['template']}.npz", True)
        x0o, y0o, s = it["box"]
        # guard: the old rule (a21_gate_prep.first_frame, crop 1.0) reproduces the C4 box
        s_ = int(round(min(W, H))); assert [int(round(min(max(bx - s_ / 2, 0), W - s_))), int(round(min(max(by - s_ / 2, 0), H - s_))), s_] == [x0o, y0o, s], it["sid"]
        x0 = int(round(min(max(mx - TXF * s, 0), W - s))); clamped += x0 in (0, W - s)
        fp = D / "frames" / f"{it['sid']}.png"; raw = fp.with_suffix(".raw.png")
        subprocess.run([FF, "-loglevel", "error", "-y", "-i", t["video"], "-frames:v", "1", str(raw)], check=True)
        im = Image.open(raw).convert("RGB"); assert im.size == (W, H), (it["sid"], im.size, W, H)
        im.crop((x0, y0o, x0 + s, y0o + s)).resize((SIDE, SIDE), Image.LANCZOS).save(fp); raw.unlink()
        r = dict(it); r.update(first_frame=str(fp), box=[x0, y0o, s], old_box=[x0o, y0o, s], mouth_xy=[round(float(mx), 1), round(float(my), 1)],
                              mouth_rel=[round((mx - x0) / s, 4), round((my - y0o) / s, 4)], g1x="x-fixed (PLAN 7.26a)")
        out.append(r); old_rel.append(((mx - x0o) / s, (my - y0o) / s)); new_rel.append(r["mouth_rel"])
    (D / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out))
    (D / "prep.json").write_text(json.dumps(dict(json.load(open(B / "prep.json")), g1x=f"C4 box with x0 moved so the true mouth x = {TXF:.4f} (S8b training median); side and y0 unchanged"), indent=1) + "\n")
    rep["sets"][st] = dict(n=len(out), clamped=clamped, old_mouth_rel_median=np.median(old_rel, 0).round(3).tolist(),
                           new_mouth_rel_median=np.median(new_rel, 0).round(3).tolist(),
                           new_x_range=[float(np.min(new_rel, 0)[0]), float(np.max(new_rel, 0)[0])])
(O / "items_prep.json").write_text(json.dumps(rep, indent=1) + "\n"); print(json.dumps(rep, indent=1))

"""PLAN 7.23 T3r: fill the out-of-frame (black) pixels of the in-home decode crops at test time.
devcrop warps the source frame to the 256 mean-face frame with warpAffine(BORDER_CONSTANT 0), so where the mouth box reaches
past the camera frame the crop is black (44 / 193 in-home clips > 2 % of pixels; 0 in every read session, a23_crop.py).
Mask (exact, same geometry as a23_crop.py): a 96-box pixel is invalid when its bilinear source sample touches outside the
image, i.e. inv(M) location sx < 0 or sx > W-1 or sy < 0 or sy > H-1 (non-missing frames only; missing frames untouched).
Fills:  rep  = edge propagation: invalid pixels take the mean of their already-valid 4-neighbours, repeated outward until
               none is left (approximates the phone-side fix warpAffine(..., BORDER_REPLICATE));            PRIMARY
        gray = invalid pixels set to .421*255 (normalises to 0, like the phone's missing frames);            descriptive
Clips with no invalid pixel keep their original npz path (byte-identical input). Writes per fill:
  a23/refill/<fill>/npz/<id>.npz (all original keys, gray96 replaced) and a23/refill/<fill>/split/roles/a20_home.jsonl
  (a25 a20_home rows, video_path swapped for changed clips). Counts only on stdout. CPU, numpy. usage: a23_refill.py"""
import json
from pathlib import Path
import numpy as np

SV = Path("/scratch/pa2753/synvid"); ROLE = SV / "a25/split/roles/a20_home.jsonl"; OUT = SV / "a23/refill"
MEAN = np.float32(0.421 * 255)


def mask_of(d):
    miss = d["missing"].astype(bool); M = d["matrix"].astype(np.float64); C = d["center"].astype(np.float64)
    W, H = float(d["width"]), float(d["height"]); T = len(miss); m = np.zeros((T, 96, 96), bool)
    ok = ~miss & np.isfinite(M).all((1, 2)) & np.isfinite(C).all(1)
    uv = np.arange(96, dtype=np.float64)
    for i in np.flatnonzero(ok):
        x1, y1 = int(round(C[i, 0] - 48)), int(round(C[i, 1] - 48))
        X, Y = np.meshgrid(x1 + uv, y1 + uv)  # X[v,u] = column, Y[v,u] = row in the 256 frame
        inv = np.linalg.inv(M[i, :, :2]); dx, dy = X - M[i, 0, 2], Y - M[i, 1, 2]
        sx = inv[0, 0] * dx + inv[0, 1] * dy; sy = inv[1, 0] * dx + inv[1, 1] * dy
        m[i] = (sx < 0) | (sx > W - 1) | (sy < 0) | (sy > H - 1)
    return m


def propagate(g, m):
    g = g.copy(); valid = ~m
    for _ in range(200):
        need = ~valid
        if not need.any(): break
        acc = np.zeros_like(g); cnt = np.zeros(g.shape, np.float32)
        for ax, sh in ((1, 1), (1, -1), (2, 1), (2, -1)):
            v = np.roll(valid, sh, ax); x = np.roll(np.where(valid, g, 0), sh, ax)
            edge = [slice(None)] * 3; edge[ax] = 0 if sh == 1 else -1; v[tuple(edge)] = False  # no wrap-around
            acc += np.where(v, x, 0); cnt += v
        new = need & (cnt > 0)
        if not new.any(): break  # frame fully invalid (cannot happen for a non-missing frame with any in-frame pixel)
        g[new] = acc[new] / cnt[new]; valid |= new
    return g


rows = [json.loads(l) for l in open(ROLE) if l.strip()]
stats = {f: dict(changed=0, pixels=0, was_black=0) for f in ("rep", "gray")}
outrows = {f: [] for f in stats}
for f in stats:
    (OUT / f / "npz").mkdir(parents=True, exist_ok=True); (OUT / f / "split/roles").mkdir(parents=True, exist_ok=True)
for r in rows:
    p = r["video_path"]; d = dict(np.load(p, allow_pickle=True)); m = mask_of(d); n = int(m.sum())
    for f in stats:
        rr = dict(r)
        if n:
            g = d["gray96"].astype(np.float32)
            g = propagate(g, m) if f == "rep" else np.where(m, MEAN, g)
            q = dict(d); q["gray96"] = g.astype(np.float16); dst = OUT / f / "npz" / Path(p).name
            np.savez(dst, **q); rr["video_path"] = str(dst); stats[f]["changed"] += 1; stats[f]["pixels"] += n
            stats[f]["was_black"] += int((d["gray96"].astype(np.float32)[m] < 1).sum())
        outrows[f].append(rr)
for f in stats:
    (OUT / f / "split/roles/a20_home.jsonl").write_text("".join(json.dumps(r) + "\n" for r in outrows[f]))
    print(f, "clips", len(rows), "changed", stats[f]["changed"], "filled pixels", stats[f]["pixels"], "of which black before", stats[f]["was_black"], flush=True)
print("REFILL DONE")

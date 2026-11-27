"""A24 7.20 V6: C4 with iPhone (v34) first frames whose face is MacBook-sized. CPU, usr2 env (numpy, PIL) + ffmpeg.
Same 30 heldout30 items as a21/gate (sentences, prompts, lengths); only first_frame / template / box change.
Templates: v34 pool clips with role gen_train and text not in heldout30, random.Random(20261205).sample of 30.
Face size in the 768 frame: K = 768 / (crop side x devcrop affine scale), scale = sqrt|det| of the devcrop matrix of
the first non-missing frame. Crop: square centred on the mouth (inverse devcrop affine, as a21_gate_prep.py), side =
min(min(W, H), 768 / (K_mac x scale)), K_mac = median K of the a21/gate MacBook templates. Per-item face_ratio = K / K_mac.
usage: v6_items.py   -> /scratch/pa2753/synvid/a24/items/v6iphone"""
import json, random, subprocess
from pathlib import Path
import numpy as np
from PIL import Image

SV = Path("/scratch/pa2753/synvid"); FFMPEG = str(SV / "envs/latentsync/bin/ffmpeg"); SIDE = 768
BASE = SV / "a21/gate"; O = SV / "a24/items/v6iphone"; (O / "frames").mkdir(parents=True, exist_ok=True)
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]


def geo(pid):
    d = np.load(SV / f"t2m2/crops/npz/{pid}.npz", allow_pickle=True)
    ok = np.nonzero(~d["missing"].astype(bool))[0]; m = d["matrix"][ok[0] if len(ok) else 0].astype(np.float64)
    cx, cy = np.linalg.solve(m[:, :2], np.array([48.0, 48.0]) - m[:, 2])
    return float(np.sqrt(abs(np.linalg.det(m[:, :2])))), float(cx), float(cy), int(d["width"]), int(d["height"])


base = jl(BASE / "items.jsonl")
K_mac = float(np.median([SIDE / (b["box"][2] * geo(b["template"])[0]) for b in base]))
pool = jl(SV / "t2m2/pool/pool.jsonl"); held = {b["text"] for b in jl(SV / "t2m2/g4/a/items.jsonl")}
cand = sorted((p for p in pool if p["src"] == "v34" and p.get("role") == "gen_train" and p["norm"] not in held), key=lambda p: p["id"])
tmpl = random.Random(20261205).sample(cand, len(base))
out = []
for b, t in zip(base, tmpl):
    fp = O / "frames" / f"{b['sid']}.png"; raw = fp.with_suffix(".raw.png")
    subprocess.run([FFMPEG, "-loglevel", "error", "-y", "-i", t["video"], "-frames:v", "1", str(raw)], check=True)
    im = Image.open(raw).convert("RGB"); W, H = im.size
    sc, cx, cy, w0, h0 = geo(t["id"]); assert (W, H) == (w0, h0), (t["id"], W, H, w0, h0)
    s = int(round(min(min(W, H), SIDE / (K_mac * sc))))
    x0 = int(round(min(max(cx - s / 2, 0), W - s))); y0 = int(round(min(max(cy - s / 2, 0), H - s)))
    im.crop((x0, y0, x0 + s, y0 + s)).resize((SIDE, SIDE), Image.LANCZOS).save(fp); raw.unlink()
    r = dict(b); r.update(first_frame=str(fp), template=t["id"], src_size=[W, H], box=[x0, y0, s],
                          mouth_xy=[round(cx, 1), round(cy, 1)], face_ratio=round(SIDE / (s * sc) / K_mac, 3))
    out.append(r)
fr = [r["face_ratio"] for r in out]
(O / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out))
prep = dict(json.load(open(BASE / "prep.json")), n=len(out), candidates=len(cand), srcs=["v34"], template_seed=20261205,
            crop="side = min(min(W,H), 768 / (K_mac * scale))", K_mac=round(K_mac, 3),
            face_ratio=dict(median=float(np.median(fr)), min=min(fr), max=max(fr), clamped=sum(r["box"][2] == min(r["src_size"]) for r in out)))
(O / "prep.json").write_text(json.dumps(prep, indent=1) + "\n")
print(json.dumps(dict(n=len(out), candidates=len(cand), K_mac=prep["K_mac"], face_ratio=prep["face_ratio"]), indent=1))

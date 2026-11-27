"""A21 gate G5 prep (README A21): items, first frames and prompts shared by every text-driven generator. CPU, usr2 env.
First frame = frame 0 of the raw video of a seeded s3 training clip (no in-home frame), cropped to a square of side
min(width, height) centred on the mouth (inverse devcrop affine), resized to 768x768.
usage: a21_gate_prep.py          gate items (30 heldout sentences, template seed 20261205) -> a21/gate
       a21_gate_prep.py S100     step-3 screen items (S100 sentences, 100 templates, seed 20261206) -> a21/S100gen
env A21_CROP=0.7: square side = 0.7 x min(W, H) (tighter mouth crop, step-6 sweep), out dir suffix _c70"""
import json, random, subprocess, sys
from math import ceil
from pathlib import Path
import numpy as np
from PIL import Image

MODE = sys.argv[1] if len(sys.argv) > 1 else "gate"
import os
CROP = float(os.environ.get("A21_CROP", "1")); SUF = "" if CROP == 1 else f"_c{round(CROP * 100)}"
# A24 S4b: A21_SRC=v34,real takes templates from iPhone training clips (default s3 = MacBook, unchanged); out dir suffix _iphone
SRCS = os.environ.get("A21_SRC", "s3").split(","); SUF += "" if SRCS == ["s3"] else "_iphone"
SV = Path("/scratch/pa2753/synvid"); O = SV / (("a21/gate" if MODE == "gate" else "a21/S100gen") + SUF); (O / "frames").mkdir(parents=True, exist_ok=True)
FFMPEG = str(SV / "envs/latentsync/bin/ffmpeg"); SIDE = 768; FPS = 25
TEMPLATE = ('A close-up, front-facing video of the person in the image, looking at the camera and speaking clearly at a '
            'calm, natural pace. The person says: "{s}" The camera is static, the lighting is even, the head stays still '
            'and the mouth is fully visible. Quiet room, clear speech, no music.')
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]


def sentence(t):
    w = ["I" + x[1:] if x == "i" or x.startswith("i'") else x for x in t.split()]
    s = " ".join(w)
    return s[0].upper() + s[1:] + "."


def first_frame(row, out):
    raw = out.with_suffix(".raw.png")
    subprocess.run([FFMPEG, "-loglevel", "error", "-y", "-i", row["video"], "-frames:v", "1", str(raw)], check=True)
    im = Image.open(raw).convert("RGB"); W, H = im.size
    d = np.load(SV / f"t2m2/crops/npz/{row['id']}.npz", allow_pickle=True)
    assert (W, H) == (int(d["width"]), int(d["height"])), (row["id"], W, H, int(d["width"]), int(d["height"]))
    ok = np.nonzero(~d["missing"].astype(bool))[0]; m = d["matrix"][ok[0] if len(ok) else 0].astype(np.float64)
    cx, cy = np.linalg.solve(m[:, :2], np.array([48.0, 48.0]) - m[:, 2])
    s = int(round(min(W, H) * CROP)); x0 = int(round(min(max(cx - s / 2, 0), W - s))); y0 = int(round(min(max(cy - s / 2, 0), H - s)))
    im.crop((x0, y0, x0 + s, y0 + s)).resize((SIDE, SIDE), Image.LANCZOS).save(out); raw.unlink()
    return dict(src_size=[W, H], box=[x0, y0, s], mouth_xy=[round(float(cx), 1), round(float(cy), 1)])


items = jl(SV / ("t2m2/g4/a/items.jsonl" if MODE == "gate" else "a21/S100/items.jsonl"))
train = {x["take_id"] for x in jl(SV / "a20/split/roles/a20_R_train.jsonl")}
held = {x["text"] for x in items}
cand = sorted((p for p in jl(SV / "t2m2/pool/pool.jsonl") if p["src"] in SRCS and p["id"] in train and (SRCS == ["s3"] or p["norm"] not in held)), key=lambda p: p["id"])
SEED = 20261205 if MODE == "gate" else 20261206
tmpl = random.Random(SEED).sample(cand, len(items))
out = []
for it, t in zip(items, tmpl):
    n = len(it["text"].split()); dur = 0.45 * n + 1.0; fp = O / "frames" / f"{it['sid']}.png"
    geo = first_frame(t, fp)
    out.append(dict(sid=it["sid"], text=it["text"], words=n, prompt=TEMPLATE.format(s=sentence(it["text"])), first_frame=str(fp),
                    template=t["id"], frames_8k1=8 * ceil(FPS * dur / 8) + 1, frames_4k1=4 * ceil(FPS * dur / 4) + 1, **geo))
(O / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out))
(O / "prep.json").write_text(json.dumps(dict(n=len(out), candidates=len(cand), side=SIDE, fps=FPS, template=TEMPLATE, crop=CROP,
                                             duration_rule="0.45 s per word + 1.0 s", seed=SEED, srcs=SRCS), indent=1) + "\n")
print(json.dumps(dict(n=len(out), candidates=len(cand), example=out[0]), indent=1))

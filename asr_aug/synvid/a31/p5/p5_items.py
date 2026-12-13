"""PLAN 7.31.8 P5 generation items (copy of a22/x_items.py; only the text source and output dir change): P5 pool
a31/p5/p5_3800.jsonl (sha256 recorded in a31/p5/items_prep.json), sid = "p5_" + pid; template for P5 position j =
order[(1200 + j) % 217] (positions continue after X[:1200], 7.24a correction). Chunks a31/p5/items_c<k> (100 items).
Original docstring: PLAN 7.22 G: generation items for X[START:END] (a22/x/x5000.jsonl, frozen, sha256 883e67ab...). Items exactly as
a24/dose_prep.py / a21_gate_prep.py S100 (same prompt template, 0.45 s/word + 1 s, first frame = frame 0 of a MacBook s3
a20_R_train clip, mouth-centred square crop, 768 px); templates = the same 217-candidate list shuffled with
random.Random(20261229), assigned round-robin by X position (each used ~5-6 times in X[:1200]). sid = xid.
Split into chunks of CHUNK items: a22/x/items_<START>_c<k>.
usage: x_items.py START END CHUNK"""
import json, random, subprocess, sys, hashlib
from math import ceil
from pathlib import Path
import numpy as np
from PIL import Image

START, END, CHUNK = map(int, sys.argv[1:4]); SV = Path("/scratch/pa2753/synvid"); O = SV / "a31/p5"
FFMPEG = str(SV / "envs/latentsync/bin/ffmpeg"); SIDE = 768; FPS = 25
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
XF = O / "p5_3800.jsonl"; SHA = hashlib.sha256(XF.read_bytes()).hexdigest()
X = [dict(xid="p5_" + r["pid"], text=r["text"], src=r["src"]) for r in jl(XF)]; assert len(X) == 3800
train = jl(SV / "a20/split/roles/a20_R_train.jsonl")
TEMPLATE = ('A close-up, front-facing video of the person in the image, looking at the camera and speaking clearly at a '
            'calm, natural pace. The person says: "{s}" The camera is static, the lighting is even, the head stays still '
            'and the mouth is fully visible. Quiet room, clear speech, no music.')


def sentence(t):
    w = ["I" + x[1:] if x == "i" or x.startswith("i'") else x for x in t.split()]
    s = " ".join(w); return s[0].upper() + s[1:] + "."


def first_frame(row, out):
    raw = out.with_suffix(".raw.png")
    subprocess.run([FFMPEG, "-loglevel", "error", "-y", "-i", row["video"], "-frames:v", "1", str(raw)], check=True)
    im = Image.open(raw).convert("RGB"); W, H = im.size
    d = np.load(SV / f"t2m2/crops/npz/{row['id']}.npz", allow_pickle=True)
    ok = np.nonzero(~d["missing"].astype(bool))[0]; m = d["matrix"][ok[0] if len(ok) else 0].astype(np.float64)
    cx, cy = np.linalg.solve(m[:, :2], np.array([48.0, 48.0]) - m[:, 2])
    s = min(W, H); x0 = int(round(min(max(cx - s / 2, 0), W - s))); y0 = int(round(min(max(cy - s / 2, 0), H - s)))
    im.crop((x0, y0, x0 + s, y0 + s)).resize((SIDE, SIDE), Image.LANCZOS).save(out); raw.unlink()
    return dict(src_size=[W, H], box=[x0, y0, s], mouth_xy=[round(float(cx), 1), round(float(cy), 1)])


tr = {x["take_id"] for x in train}
cand = sorted((p for p in jl(SV / "t2m2/pool/pool.jsonl") if p["src"] == "s3" and p["id"] in tr), key=lambda p: p["id"])
order = cand[:]; random.Random(20261229).shuffle(order)
(O / "frames").mkdir(parents=True, exist_ok=True); nchunk = 0
for c0 in range(START, END, CHUNK):
    D = O / f"items_c{nchunk:02d}"; D.mkdir(parents=True, exist_ok=True); out = []
    for j in range(c0, min(c0 + CHUNK, END)):
        x = X[j]; sid, t = x["xid"], x["text"]; tm = order[(1200 + j) % len(order)]; n = len(t.split()); dur = 0.45 * n + 1.0
        fp = O / "frames" / f"{sid}.png"; geo = first_frame(tm, fp)
        out.append(dict(sid=sid, text=t, words=n, prompt=TEMPLATE.format(s=sentence(t)), first_frame=str(fp), template=tm["id"],
                        frames_8k1=8 * ceil(FPS * dur / 8) + 1, frames_4k1=4 * ceil(FPS * dur / 4) + 1, src=x["src"], **geo))
    (D / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out))
    (D / "prep.json").write_text(json.dumps(dict(n=len(out), x_range=[c0, c0 + len(out)], candidates=len(cand), side=SIDE, fps=FPS,
                                                 template=TEMPLATE, duration_rule="0.45 s per word + 1.0 s", template_seed=20261229, template_offset=1200, p5_sha256=SHA), indent=1) + "\n")
    print(D, len(out), flush=True); nchunk += 1

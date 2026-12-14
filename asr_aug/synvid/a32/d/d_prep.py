"""PLAN 8.4.2 phase D items (D70): copy of a24/conf_prep.py (conf40 rule) with new seeds 20261214 / 20261215, plus text not in B70
and not in any items.jsonl under /scratch/pa2753/synvid, and templates excluding every B70 template clip. Header of the original:
A24 confirmation set for C4 (PLAN.md 7.12): sentences never used to choose a config and never seen by the S8b LoRA.
CPU, usr2 env. Output a24/conf/gate (items.jsonl, prep.json, frames/) in the a21/gate layout, plus a24/conf/g4/a/items.jsonl
(sid, text, real_id) for the real reference (g4.py realref with T2M2_G4=a24/conf/g4).
Sentence rule: pool clips kept by t2m2/pool.py (eval clips and eval texts already excluded), role gen_train, source s3 or
s3ov (MacBook; S8b trained on iPhone clips only), 3-12 words, text not in heldout30, text not spoken in any iPhone (real,
v34) pool clip, one clip per text, devcrop npz with <= 5 % missing frames. N sentences sampled with seed 20261124.
First frames: the G5 rule (a21_gate_prep.py): frame 0 of a seeded s3 a20-R_train clip, square min(W, H) round the mouth,
768x768; templates exclude the chosen clips and any clip whose text is a chosen sentence. Length rule as G5.
usage: conf_prep.py [N=40]"""
import json, random, subprocess, sys
from math import ceil
from pathlib import Path
import numpy as np
from PIL import Image

N = int(sys.argv[1]) if len(sys.argv) > 1 else 70
SV = Path("/scratch/pa2753/synvid"); O = SV / "a32/d/gate"; (O / "frames").mkdir(parents=True, exist_ok=True)
G4 = SV / "a32/d/g4/a"; G4.mkdir(parents=True, exist_ok=True)
FFMPEG = str(SV / "envs/latentsync/bin/ffmpeg"); SIDE = 768; FPS = 25
TEMPLATE = ('A close-up, front-facing video of the person in the image, looking at the camera and speaking clearly at a '
            'calm, natural pace. The person says: "{s}" The camera is static, the lighting is even, the head stays still '
            'and the mouth is fully visible. Quiet room, clear speech, no music.')
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]


def sentence(t):  # = a21_gate_prep.sentence
    w = ["I" + x[1:] if x == "i" or x.startswith("i'") else x for x in t.split()]
    s = " ".join(w)
    return s[0].upper() + s[1:] + "."


def first_frame(row, out):  # = a21_gate_prep.first_frame, crop 1.0
    raw = out.with_suffix(".raw.png")
    subprocess.run([FFMPEG, "-loglevel", "error", "-y", "-i", row["video"], "-frames:v", "1", str(raw)], check=True)
    im = Image.open(raw).convert("RGB"); W, H = im.size
    d = np.load(SV / f"t2m2/crops/npz/{row['id']}.npz", allow_pickle=True)
    assert (W, H) == (int(d["width"]), int(d["height"])), row["id"]
    ok = np.nonzero(~d["missing"].astype(bool))[0]; m = d["matrix"][ok[0] if len(ok) else 0].astype(np.float64)
    cx, cy = np.linalg.solve(m[:, :2], np.array([48.0, 48.0]) - m[:, 2])
    s = min(W, H); x0 = int(round(min(max(cx - s / 2, 0), W - s))); y0 = int(round(min(max(cy - s / 2, 0), H - s)))
    im.crop((x0, y0, x0 + s, y0 + s)).resize((SIDE, SIDE), Image.LANCZOS).save(out); raw.unlink()
    return dict(src_size=[W, H], box=[x0, y0, s], mouth_xy=[round(float(cx), 1), round(float(cy), 1)])


pool = [p for p in jl(SV / "t2m2/pool/pool.jsonl") if "drop" not in p]
held = {x["text"] for x in jl(SV / "t2m2/g4/a/items.jsonl")}
N_ = lambda t: " ".join(__import__("re").sub(r"[^a-z' ]", " ", (t or "").lower().replace("-", " ")).split())
used, n_files = set(), 0  # 8.4.2: every sentence any synvid item set has used (B70 included)
for f in sorted(subprocess.run(["find", str(SV), "-name", "items.jsonl", "-not", "-path", str(SV / "a32/d") + "/*"],
                               capture_output=True, text=True).stdout.split()):
    n_files += 1
    for r in jl(f):
        if isinstance(r, dict) and r.get("text"): used.add(N_(r["text"]))
b70t = {N_(r["text"]) for f in ("a21/gate/items.jsonl", "a24/conf/gate/items.jsonl") for r in jl(SV / f)}
b70tmpl = {r["template"] for f in ("a21/gate/items.jsonl", "a24/conf/gate/items.jsonl") for r in jl(SV / f)}
assert b70t <= used and len(b70tmpl) >= 40, (len(b70t - used), len(b70tmpl))  # 61 distinct: heldout30 and conf40 share 9 template clips
held |= used
iphone = {p["norm"] for p in pool if p["src"] in ("real", "v34")}
by = {}
for p in sorted(pool, key=lambda p: p["id"]):
    if p["src"] in ("s3", "s3ov") and p.get("role") == "gen_train" and 3 <= len(p["norm"].split()) <= 12 \
            and p["norm"] not in held and p["norm"] not in iphone:
        by.setdefault(p["norm"], []).append(p)
cand = []
for t, ps in sorted(by.items()):
    if len(ps) != 1:
        continue
    f = SV / f"t2m2/crops/npz/{ps[0]['id']}.npz"
    if f.exists():
        with np.load(f, allow_pickle=True) as z:
            if len(z["missing"]) and z["missing"].astype(bool).mean() <= 0.05:
                cand.append(ps[0])
pick = sorted(random.Random(20261214).sample(cand, N), key=lambda p: p["id"])
chosen_ids = {p["id"] for p in pick}; chosen_txt = {p["norm"] for p in pick}
train = {x["take_id"] for x in jl(SV / "a20/split/roles/a20_R_train.jsonl")}
tc = sorted((p for p in pool if p["src"] == "s3" and p["id"] in train and p["id"] not in chosen_ids and p["norm"] not in chosen_txt and p["id"] not in b70tmpl),
            key=lambda p: p["id"])
tmpl = random.Random(20261215).sample(tc, N)
out, g4 = [], []
for i, (p, t) in enumerate(zip(pick, tmpl)):
    sid = f"d_{i:02d}"; n = len(p["norm"].split()); dur = 0.45 * n + 1.0; fp = O / "frames" / f"{sid}.png"
    geo = first_frame(t, fp)
    out.append(dict(sid=sid, text=p["norm"], words=n, prompt=TEMPLATE.format(s=sentence(p["norm"])), first_frame=str(fp),
                    template=t["id"], frames_8k1=8 * ceil(FPS * dur / 8) + 1, frames_4k1=4 * ceil(FPS * dur / 4) + 1, **geo))
    g4.append(dict(sid=sid, text=p["norm"], real_id=p["id"]))
(O / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out))
(G4 / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in g4))
(O / "prep.json").write_text(json.dumps(dict(n=N, candidates=len(cand), template_candidates=len(tc), side=SIDE, fps=FPS,
                                             template=TEMPLATE, crop=1.0, duration_rule="0.45 s per word + 1.0 s",
                                             seed_sentences=20261214, seed_templates=20261215, srcs=["s3"], excluded_texts=len(used),
                                             item_files=n_files, excluded_b70_templates=len(b70tmpl)), indent=1) + "\n")
print(json.dumps(dict(n=N, candidates=len(cand), template_candidates=len(tc), excluded_texts=len(used), item_files=n_files,
                      by_src={s: sum(p["src"] == s for p in pick) for s in ("s3", "s3ov")}, example=out[0]["text"])))

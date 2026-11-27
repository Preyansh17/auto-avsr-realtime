"""A24 7.15 dose ladder prep (PLAN 7.15 / 7.17). CPU, usr2 env. Rebuilds the A21 text lists exactly as a21/a21_prep.py
(same DailyDialog pool, length 3-10, A18 leak block, known = all words in the a20_R_train vocabulary, known shuffled with
random.Random(20261201); S100 = known[:100]) and adds:
  K127  known[100:227]  - the rest of the known-word sentences (S227 = S100 + K127)
  N343  random.Random(20261207).sample(other, 343), other = sentences with >= 1 word outside the vocabulary (S570 = S227 + N343)
Items for the 470 new sentences as a21_gate_prep.py S100 (same prompt template, 0.45 s/word + 1 s, first frame = frame 0
of a MacBook s3 a20_R_train clip, mouth-centred square crop, 768 px); templates: the same candidate list, shuffled with
random.Random(20261208) and assigned round-robin (470 > 217 candidates, so each is used 2-3 times). sids a24k_0000..,
a24n_0000... Split into C chunks (a24/dose/items_c<k>) for parallel generation.
usage: dose_prep.py C"""
import json, glob, random, subprocess, sys
from math import ceil
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, "/scratch/pa2753/synvid/t2m2/code")
from phonemize import norm

C = int(sys.argv[1]); SV = Path("/scratch/pa2753/synvid"); O = SV / "a24/dose"; TH = "/scratch/th3482/Dysarthric_ASR/data/patients"
FFMPEG = str(SV / "envs/latentsync/bin/ffmpeg"); SIDE = 768; FPS = 25
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
# --- text, exactly as a21_prep.py ---
train = jl(SV / "a20/split/roles/a20_R_train.jsonl"); vocab = {w for r in train for w in norm(r["norm"])}
txt = lambda r: [r.get(k) for k in ("raw_sentence", "transcript", "norm", "text") if isinstance(r.get(k), str)]
block = set()
for f in glob.glob(f"{TH}/splits/*/roles/*.jsonl") + [f"{SV}/v0/split/roles/v0_T.jsonl", f"{SV}/v0/split/roles/v0_val.jsonl", f"{SV}/t2m2/pool/pool.jsonl"]:
    try: rs = jl(f)
    except Exception as e: print("skip", f, e); continue
    for r in rs:
        for t in txt(r): block |= {t.strip().lower(), " ".join(norm(t))}
known, other, seen = [], [], set()
for r in jl(SV / "t2m2/text/dd_pool.jsonl"):
    ws = norm(r["norm"]); t = " ".join(ws)
    if not (3 <= len(ws) <= 10) or t in seen: continue
    seen.add(t)
    if t in block or r["text"].strip().lower() in block: continue
    (known if all(w in vocab for w in ws) else other).append(t)
random.Random(20261201).shuffle(known)
s100 = [x["text"] for x in jl(SV / "a21/S100/items.jsonl")]
assert known[:100] == s100, "known[:100] does not reproduce S100"
k127 = known[100:]; assert len(k127) == 127, len(k127)
n343 = random.Random(20261207).sample(other, 343)
# --- items, as a21_gate_prep.py S100 ---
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
order = cand[:]; random.Random(20261208).shuffle(order)
new = [(f"a24k_{j:04d}", t) for j, t in enumerate(k127)] + [(f"a24n_{j:04d}", t) for j, t in enumerate(n343)]
(O / "frames").mkdir(parents=True, exist_ok=True); out = []
for j, (sid, t) in enumerate(new):
    tm = order[j % len(order)]; n = len(t.split()); dur = 0.45 * n + 1.0; fp = O / "frames" / f"{sid}.png"
    geo = first_frame(tm, fp)
    out.append(dict(sid=sid, text=t, words=n, prompt=TEMPLATE.format(s=sentence(t)), first_frame=str(fp), template=tm["id"],
                    frames_8k1=8 * ceil(FPS * dur / 8) + 1, frames_4k1=4 * ceil(FPS * dur / 4) + 1, **geo))
(O / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out))
prep = dict(n=len(out), k127=len(k127), n343=len(n343), candidates=len(cand), side=SIDE, fps=FPS, template=TEMPLATE,
            duration_rule="0.45 s per word + 1.0 s", text_seed_new=20261207, template_seed=20261208,
            n343_new_word_types=len({w for t in n343 for w in t.split()} - vocab), n343_words=sum(len(t.split()) for t in n343))
(O / "prep.json").write_text(json.dumps(prep, indent=1) + "\n")
for k in range(C):  # interleaved chunks: every chunk gets known and new-word items
    d = O / f"items_c{k}"; d.mkdir(exist_ok=True)
    (d / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out[k::C])); (d / "prep.json").write_text(json.dumps(prep) + "\n")
print(json.dumps(prep, indent=1))

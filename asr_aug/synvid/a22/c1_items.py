"""PLAN 7.22 C1: B70 items (a21/gate heldout30 + a24/conf/gate conf40) with only the first frame replaced by frame 0 of an
in-home clip (patient's iPhone 17 Pro at home), face scaled to the MacBook template size (V6 rule). Sentences, prompts and
lengths unchanged, so each item pairs with the existing C4 run on the same sentence (MacBook first frame).
Templates: the 193 in-home clips of Tianyu's dc_home_all (both day folds pooled: the gate scores B70 sentences, not in-home
clips), random.Random(20261226).sample of 70 (no reuse); clips whose devcrop npz has no detected frame are skipped.
Face size in the 768 frame: K = 768 / (crop side x devcrop scale); K_mac = median K of the 70 MacBook templates; side =
min(min(W, H), 768 / (K_mac x scale)); per-item face_ratio = K / K_mac (1.0 = matched; > 1 where the side is clamped).
usage: c1_items.py  -> /scratch/pa2753/synvid/a22/c1/items_{h,c} (one dir per set, gate.sbatch format). CPU node only."""
import json, random, subprocess
from pathlib import Path
import numpy as np
from PIL import Image

SV = Path("/scratch/pa2753/synvid"); FFMPEG = str(SV / "envs/latentsync/bin/ffmpeg"); SIDE = 768
HOME = "/scratch/th3482/Dysarthric_ASR/data/patients/splits/semg3_rcv_20261109_v1/roles/dc_home_all.jsonl"
SETS = {"h": SV / "a21/gate", "c": SV / "a24/conf/gate"}
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]


def geo(npz):
    d = np.load(npz, allow_pickle=True); miss = d["missing"].astype(bool)
    if miss.all(): return None
    m = d["matrix"][int(np.nonzero(~miss)[0][0])].astype(np.float64)
    cx, cy = np.linalg.solve(m[:, :2], np.array([48.0, 48.0]) - m[:, 2])
    return float(np.sqrt(abs(np.linalg.det(m[:, :2])))), float(cx), float(cy), int(d["width"]), int(d["height"])


base = {st: jl(d / "items.jsonl") for st, d in SETS.items()}
K_mac = float(np.median([SIDE / (b["box"][2] * geo(SV / f"t2m2/crops/npz/{b['template']}.npz")[0]) for v in base.values() for b in v]))
home = sorted(jl(HOME), key=lambda r: r["take_id"])
order = random.Random(20261226).sample(home, len(home))
rep = dict(K_mac=round(K_mac, 3), template_seed=20261226, skipped_no_face=0, sets={})
it = iter(order)
for st, items in base.items():
    O = SV / f"a22/c1/items_{st}"; (O / "frames").mkdir(parents=True, exist_ok=True); out = []
    for b in items:
        while True:
            t = next(it); g = geo(t["video_path"])
            if g: break
            rep["skipped_no_face"] += 1
        sc, cx, cy, w0, h0 = g
        fp = O / "frames" / f"{b['sid']}.png"; raw = fp.with_suffix(".raw.png")
        subprocess.run([FFMPEG, "-loglevel", "error", "-y", "-i", t["source_video"], "-frames:v", "1", str(raw)], check=True)
        im = Image.open(raw).convert("RGB"); W, H = im.size; assert (W, H) == (w0, h0), (t["take_id"], W, H, w0, h0)
        s = int(round(min(min(W, H), SIDE / (K_mac * sc))))
        x0 = int(round(min(max(cx - s / 2, 0), W - s))); y0 = int(round(min(max(cy - s / 2, 0), H - s)))
        im.crop((x0, y0, x0 + s, y0 + s)).resize((SIDE, SIDE), Image.LANCZOS).save(fp); raw.unlink()
        r = dict(b); r.update(first_frame=str(fp), template=f"home:{t['take_id']}", template_date=str(t.get("date"))[-5:],
                              src_size=[W, H], box=[x0, y0, s], mouth_xy=[round(cx, 1), round(cy, 1)],
                              face_ratio=round(SIDE / (s * sc) / K_mac, 3))
        out.append(r)
    (O / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out))
    pj = SETS[st] / "prep.json"
    prep = dict(json.load(open(pj)) if pj.exists() else {}, n=len(out), srcs=["in-home dc_home_all"], template_seed=20261226,
                K_mac=round(K_mac, 3), crop="side = min(min(W,H), 768 / (K_mac * scale))")
    (O / "prep.json").write_text(json.dumps(prep, indent=1) + "\n")
    fr = [r["face_ratio"] for r in out]
    rep["sets"][st] = dict(n=len(out), face_ratio=dict(median=float(np.median(fr)), min=min(fr), max=max(fr)),
                           clamped=sum(r["box"][2] == min(r["src_size"]) for r in out),
                           dates={d: sum(r["template_date"] == d for r in out) for d in sorted({r["template_date"] for r in out})})
(SV / "a22/c1/prep.json").write_text(json.dumps(rep, indent=1) + "\n"); print(json.dumps(rep, indent=1))

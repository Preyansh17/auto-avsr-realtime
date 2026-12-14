"""Side-by-side clips: real | V5 s1 | V5 s3 | C4 s1, B70 sentences (heldout30 a_* + conf40 c_*), caption = the sentence.
Sentences drawn at random (Random(20261214)), 4 per set, among those with all four tiles; no picking by look.
Every synthetic clip is paired with the patient's real recording of the same sentence (a22/b/runs.tsv real rows).
Tiles are the 96x96 gray mouth crops the reader sees (gray96 in the devcrop npz), shown at 240 px. Cluster only.
Run: envs/devcrop/bin/python sbs_v5.py  ->  a32/sbs_v5/<sid>.mp4 + index.md
"""
import json, random
from pathlib import Path
import numpy as np, cv2

SV = Path("/scratch/pa2753/synvid"); O = SV / "a32/sbs_v5"; O.mkdir(parents=True, exist_ok=True)
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
runs = {l.split("\t")[0]: l.rstrip("\n").split("\t") for l in open(SV / "a22/b/runs.tsv") if l.strip()}
real = {}
for k in ("real_h", "real_c"):
    for r in jl(runs[k][4]): real[r["sid"]] = r
c4 = {}
for k in ("c4_h_s1", "c4_c_s1"):
    for r in jl(runs[k][4]): c4[r["sid"]] = r


def v5(sd, sid):
    d = SV / ("a24/v/v5_s%d" % sd if sid.startswith("a_") else "a32/gen/v5c_s%d" % sd)
    p = d / "npz" / (sid + ".npz")
    return p if p.exists() else None


def text_of(sid):
    d = SV / ("a24/v/v5_s1" if sid.startswith("a_") else "a32/gen/v5c_s1")
    for r in jl(d / "check.jsonl"):
        if r["sid"] == sid: return r["text"]
    return real[sid]["transcript"]


ok = sorted(s for s in real if s in c4 and v5(1, s) and v5(3, s) and Path(c4[s]["npz_path"]).exists() and Path(real[s]["npz_path"]).exists())
h = [s for s in ok if s.startswith("a_")]; c = [s for s in ok if s.startswith("c_")]
rr = random.Random(20261214); pick = sorted(rr.sample(h, 4) + rr.sample(c, 4))
T = 240; H = 56; COL = [(255, 255, 255), (80, 220, 80), (60, 180, 60), (80, 160, 255)]
LAB = ["real", "V5 seed 1", "V5 seed 3", "C4 seed 1"]
idx = ["| clip | sentence | words |", "|---|---|---|"]
for sid in pick:
    paths = [real[sid]["npz_path"], v5(1, sid), v5(3, sid), c4[sid]["npz_path"]]
    fr = []
    for p in paths:
        with np.load(p) as z: fr.append(np.clip(np.rint(z["gray96"].astype(np.float32)), 0, 255).astype(np.uint8))
    n = max(len(f) for f in fr); txt = text_of(sid)
    out = cv2.VideoWriter(str(O / f"{sid}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25, (T * 4, T + H + 22))
    for t in range(n):
        cv = np.zeros((T + H + 22, T * 4, 3), np.uint8)
        cv2.putText(cv, f'"{txt}"', (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
        for i, g in enumerate(fr):
            im = cv2.resize(g[min(t, len(g) - 1)], (T, T), interpolation=cv2.INTER_CUBIC)
            cv[H:H + T, i * T:(i + 1) * T] = im[..., None]
            cv2.putText(cv, f"{LAB[i]}  ({len(g) / 25:.1f}s)", (i * T + 4, H - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COL[i], 1)
            if t >= len(g): cv2.putText(cv, "ended", (i * T + 90, H + T - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 1)
        out.write(cv)
    out.release(); idx.append(f"| {sid}.mp4 | {txt} | {len(txt.split())} |")
(O / "index.md").write_text("Tiles left to right: real, V5 seed 1, V5 seed 3, C4 seed 1 (same sentence, same first-frame template for V5 and C4). "
                            "96x96 mouth crops as the reader sees them; clips start at frame 0, not aligned to speech onset; V5 = C4 + DurationHead.\n\n" + "\n".join(idx) + "\n")
print("rendered", pick)

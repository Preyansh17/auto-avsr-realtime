"""Side-by-side clips: real | V5 s1 | V5 s3 | C4 s1, B70 sentences (heldout30 a_* + conf40 c_*), caption = the sentence.
Sentences drawn at random (Random(20261214)), 4 per set, among those with all four tiles; no picking by look.
Every synthetic clip is paired with the patient's real recording of the same sentence (a22/b/runs.tsv real rows).
Tiles are the 96x96 gray mouth crops the reader sees (gray96 in the devcrop npz), shown at 240 px. Cluster only.
Run: envs/devcrop/bin/python sbs_v5.py  ->  a32/sbs_v5/<sid>.mp4 + index.md
"""
import json, random
from pathlib import Path
import sys, numpy as np, cv2
sys.path.insert(0, "/scratch/pa2753/synvid/a32"); import common as C
THR = json.load(open("/scratch/pa2753/synvid/a32/instr/instr.json"))["thr"]

SV = Path("/scratch/pa2753/synvid"); O = SV / "a32/sbs_v5_pairs2"; O.mkdir(parents=True, exist_ok=True)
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
rr = random.Random(20261214); pick = [sorted(rr.sample(h, 4))[0], sorted(rr.sample(c, 4))[0]]
T = 288; H = 60
SYN = [("v5s1", "V5 seed 1", 1), ("v5s3", "V5 seed 3", 3), ("c4s1", "C4 seed 1", None)]
idx = ["| clip | sentence |", "|---|---|"]
def load(p):
    z = C.load(p); S = C.series(z); sp = C.activity(S["a"], THR)[0] if S else None
    return np.clip(np.rint(z["gray96"].astype(np.float32)), 0, 255).astype(np.uint8), sp
for sid in pick:
    txt = text_of(sid); rl, rsp = load(real[sid]["npz_path"])
    for tag, lab, sd in SYN:
        sy, ssp = load(v5(sd, sid) if sd else c4[sid]["npz_path"]); n = max(len(rl), len(sy))
        out = cv2.VideoWriter(str(O / f"{sid}_{tag}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25, (T * 2, T + H))
        for t in range(n):
            cv = np.zeros((T + H, T * 2, 3), np.uint8)
            cv2.putText(cv, f'"{txt}"', (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            for i, (g, nm, sp) in enumerate(((rl, "REAL", rsp), (sy, lab.upper(), ssp))):
                im = cv2.resize(g[min(t, len(g) - 1)], (T, T), interpolation=cv2.INTER_CUBIC)
                cv[H:H + T, i * T:(i + 1) * T] = im[..., None]
                cv2.putText(cv, f"{nm}  lips move {(sp[1] - sp[0] + 1) / 25:.2f}s" if sp else f"{nm}  no lip motion found", (i * T + 6, H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 220, 80) if i else (255, 255, 255), 2)
                on = sp is not None and sp[0] <= t <= sp[1]
                cv2.rectangle(cv, (i * T, H), (i * T + T - 1, H + T - 1), (0, 220, 0) if on else (90, 90, 90), 4)
                if t >= len(g): cv2.putText(cv, "ended", (i * T + 110, H + T - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            out.write(cv)
        out.release()
    idx.append(f"| {sid} | {txt} |")
(O / "index.md").write_text("Each sentence: 3 clips, real (left) vs V5 s1 / V5 s3 / C4 s1 (right). Label = duration of lip movement (a32 activity detector, PLAN 8.1b.3), not clip length; green border = frames inside it, grey = outside. 96x96 mouth crops, start at frame 0.\n\n" + "\n".join(idx) + "\n")
print("rendered", pick)

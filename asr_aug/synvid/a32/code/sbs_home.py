"""Clips generated from in-home first frames (V5-home, PLAN 8.2 arm C) that are closest to the real in-home clips.
Score (reference-free, per clip): mean over F1 + F2 features of |x - median(T_home)| / SD(T_home), T_home = all real in-home
reference clips (C.references(), src == home). Lower = closer to the real in-home distribution. Only clips that passed the audio
check (seed 1, ok) are ranked. Display: the 4 best synthetic clips, each next to the real in-home clip with the smallest feature
distance to it. NOT a paired comparison: the real clip says a different sentence (no real take of the synthetic sentence exists).
Run in devcrop env on a CPU node: envs/devcrop/bin/python sbs_home.py -> a32/sbs_home/{clip_k.mp4, index.md, picks.json}. Cluster only."""
import glob, json, os, sys
from pathlib import Path
import numpy as np, cv2

sys.path.insert(0, "/scratch/pa2753/synvid/a32")
import common as C
from common import SV, A32, jl, F1, F2

O = A32 / "sbs_home"; O.mkdir(exist_ok=True)
THR = json.load(open(A32 / "instr/instr.json"))["thr"]; BETA = json.load(open(A32 / "s0/decisions.json"))["ema_beta"]
KEYS = F1 + F2


def feat(npz, words):
    try:
        with np.load(npz, allow_pickle=True) as z: d = C.features({k: z[k] for k in z.files}, words, THR, BETA)
    except Exception: return None
    return None if "bad" in d or "start" not in d else d


T = []
for r in C.references():
    if r["src"] != "home": continue
    d = feat(r["npz"], r["words"])
    if d: T.append({**r, **d})
X = np.array([[c.get(k, np.nan) for k in KEYS] for c in T], float)
med = np.nanmedian(X, 0); sd = np.nanstd(X, 0); sd = np.where(sd > 0, sd, np.nan)
dist = lambda c: float(np.nanmean(np.abs(np.array([c.get(k, np.nan) for k in KEYS], float) - med) / sd))
print("home reference clips", len(T))

S = []
for d in sorted(glob.glob(str(A32 / "gen/v5h_c*"))):
    for c in jl(f"{d}/check.jsonl"):
        if int(c["seed"]) != 1 or not c["ok"]: continue
        npz = f"{d}/npz/{c['sid']}.npz"
        if not os.path.exists(npz): continue
        f = feat(npz, max(len(c["text"].split()), 1))
        if f: S.append({**f, "sid": c["sid"], "text": c["text"], "npz": npz, "score": dist(f)})
S.sort(key=lambda c: c["score"]); print("scored V5-home clips", len(S), "median score", np.median([c["score"] for c in S]),
                                       "real in-home clips' own median", np.median([dist(c) for c in T]))


def nearest_real(s):
    best = None
    for c in T:
        v = np.nanmean(np.abs(np.array([c.get(k, np.nan) for k in KEYS], float) - np.array([s.get(k, np.nan) for k in KEYS], float)) / sd)
        if best is None or v < best[0]: best = (v, c)
    return best[1]


def load(npz):
    z = C.load(npz); Sx = C.series(z); sp = C.activity(Sx["a"], THR)[0] if Sx else None
    return np.clip(np.rint(z["gray96"].astype(np.float32)), 0, 255).astype(np.uint8), sp


import textwrap
Tp = 288; H = 118; picks = []; idx = ["| clip | synthetic sentence | real in-home sentence | score (lower=closer) |", "|---|---|---|---|"]
used_real = set()
for k, s in enumerate(S[:12]):
    if len(picks) == 4: break
    r = nearest_real(s)
    if r["id"] in used_real: continue
    used_real.add(r["id"]); picks.append((s, r))
for k, (s, r) in enumerate(picks, 1):
    (rg, rsp), (sg, ssp) = load(r["npz"]), load(s["npz"]); n = max(len(rg), len(sg))
    out = cv2.VideoWriter(str(O / f"clip{k}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25, (Tp * 2, Tp + H))
    for t in range(n):
        cv = np.zeros((Tp + H, Tp * 2, 3), np.uint8)
        for i, (g, sp, nm, txt, col) in enumerate(((rg, rsp, "REAL in-home", r["norm"], (255, 255, 255)),
                                                    (sg, ssp, "V5-home (synthetic)", s["text"], (80, 220, 80)))):
            cv2.putText(cv, nm, (i * Tp + 6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
            for li, ln in enumerate(textwrap.wrap(f'"{txt}"', 31)[:3]): cv2.putText(cv, ln, (i * Tp + 6, 42 + 18 * li), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
            cv2.putText(cv, f"lips move {(sp[1] - sp[0] + 1) / 25:.2f}s", (i * Tp + 6, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
            im = cv2.resize(g[min(t, len(g) - 1)], (Tp, Tp), interpolation=cv2.INTER_CUBIC)
            cv[H:H + Tp, i * Tp:(i + 1) * Tp] = im[..., None]
            on = sp is not None and sp[0] <= t <= sp[1]
            cv2.rectangle(cv, (i * Tp, H), (i * Tp + Tp - 1, H + Tp - 1), (0, 220, 0) if on else (90, 90, 90), 4)
        out.write(cv)
    out.release()
    idx.append(f"| clip{k}.mp4 ({s['sid']}) | {s['text']} | {r['norm']} | {s['score']:.2f} |")
(O / "picks.json").write_text(json.dumps([dict(synthetic=s["npz"], real=r["npz"], score=s["score"]) for s, r in picks], indent=1))
(O / "index.md").write_text("Left: real in-home clip nearest in F1+F2 feature space to the synthetic clip (different sentence: UNPAIRED). Right: V5-home "
                            "clip (in-home first frame, C4 prompt + DurationHead), among the best-scoring of all V5-home clips that passed the audio "
                            "check. Score = mean |x - median(T_home)| / SD over F1+F2 features. Green border = lip movement (a32 detector).\n\n" + "\n".join(idx) + "\n")
print("done", [(s["sid"], round(s["score"], 2)) for s, r in picks])

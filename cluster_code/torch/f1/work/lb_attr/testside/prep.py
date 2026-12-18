# Build per-clip frame counts, map projections of all rows of all submissions for relevant clips; save pickle.
import sys, pickle, unicodedata
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "/scratch/pa2753/f1/repo/src")
ROOT = Path("/scratch/pa2753/f1"); DATA = ROOT/"data"; OUT = ROOT/"work/lb_attr/testside"
from submission import track_csv
SUBS = dict(v4a="sub_v4a_drive", v4b="sub_v4b_drive_span06", v4c="sub_v4c_drive_refine", v4e="sub_v4e_pathaudio_ends",
            v4g="sub_v4g_endstack", v4h="sub_v4h_endstack3", v4l="sub_v4l_seam", v4m="sub_v4m_anchor")
pairs = pd.read_csv(ROOT/"preds/test_chains/pairs_test.csv")
chains = pd.read_csv(ROOT/"preds/test_chains/chains_test.csv")
z = np.load(ROOT/"preds/anchor/anchors_test.npz")
A = {k: z[k] for k in z.files}
ids = sorted(set(pairs.clip_a) | set(pairs.clip_b) | set(A["clip_ids"]))
n = {}
for c in ids:
    n[c] = int(np.load(ROOT/"work/thumbs_u8/test"/f"{c}.npy", mmap_mode="r").shape[0])
print("clips", len(ids), "n range", min(n.values()), max(n.values()))
MAP = {}
def mapxy(t):
    if t not in MAP:
        m = pd.read_csv(track_csv(DATA, t)).sort_values("fraction")
        f = np.r_[m.fraction.to_numpy(), 1.0 + m.fraction.iloc[0]]
        xy = np.r_[m[["x_m","y_m"]].to_numpy(), m[["x_m","y_m"]].to_numpy()[:1]]
        seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        MAP[t] = (f, xy, seg.sum())
    return MAP[t]
def project(t, pts):
    f, xy, _ = mapxy(t); a, b = xy[:-1], xy[1:]; d = b - a; out = []
    for p in pts:
        u = np.clip(((p - a) * d).sum(1) / ((d * d).sum(1) + 1e-12), 0, 1)
        e = np.linalg.norm(a + u[:, None] * d - p, axis=1); k = e.argmin()
        out.append(f[k] + u[k] * (f[k+1] - f[k]))
    return np.mod(np.array(out), 1.0)
wrap = lambda x: (x + 0.5) % 1.0 - 0.5
QS = np.array([0.25,0.35,0.45,0.55,0.65,0.75])
res = {}
for s, fn in SUBS.items():
    df = pd.read_csv(ROOT/"preds/sub"/f"{fn}.csv").set_index("clip_id")
    sub = df.loc[ids]
    K = np.zeros((len(ids), 8))  # unwrapped fractions at knots: 0, QS x6, T
    PF = np.zeros((len(ids), 6))
    for i, c in enumerate(ids):
        r = sub.loc[c]; t = r.track
        P = np.c_[[r[f"x{k}"] for k in range(1,7)], [r[f"y{k}"] for k in range(1,7)]]
        pf = project(t, P); PF[i] = pf
        f = [r.fraction_start]
        for k in range(6): f.append(f[-1] + wrap(pf[k] - f[-1]))
        f.append(f[-1] + wrap(r.fraction_end - f[-1]))
        K[i] = f
    res[s] = dict(K=K, PF=PF, xy=sub[[f"{a}{k}" for k in range(1,7) for a in "xy"]].to_numpy(),
                  fs=sub.fraction_start.to_numpy(), fe=sub.fraction_end.to_numpy())
    print(s, "done", flush=True)
trk = {c: t for c, t in zip(A["clip_ids"], A["track"])}
sub0 = pd.read_csv(ROOT/"preds/sub/sub_v4a_drive.csv").set_index("clip_id")
track = sub0.track.reindex(ids).to_numpy()
L = {t: mapxy(t)[2] for t in set(track)}
pickle.dump(dict(ids=ids, n=n, track=track, L=L, res=res, A=A, QS=QS), open(OUT/"prep.pkl", "wb"))

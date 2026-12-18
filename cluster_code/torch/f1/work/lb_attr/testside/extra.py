import numpy as np, pandas as pd
from pathlib import Path
W = Path("/scratch/pa2753/f1/work/lb_attr/testside"); rng = np.random.default_rng(0)
def cboot(v, cl, B=2000):
    u, inv = np.unique(cl, return_inverse=True); C = len(u); S = np.bincount(inv, weights=v, minlength=C); n = np.bincount(inv, minlength=C).astype(float)
    m0 = S.sum() / n.sum(); out = []
    for _ in range(B):
        w = np.bincount(rng.integers(0, C, C), minlength=C); out.append((w @ S) / (w @ n))
    return m0, np.percentile(out, [2.5, 97.5])
PD = pd.read_csv(W/"pair_inconsistency.csv")
print("TEST-ONLY pairs (", (PD.cls=="test-only").sum(), ") mean|d| step deltas (m), chain bootstrap")
P = PD[PD.cls == "test-only"]
for a, b in (("v4a","v4h"),("v4e","v4h"),("v4a","v4l"),("v4e","v4l"),("v4h","v4l")):
    m, ci = cboot((P[f"mean_{b}"] - P[f"mean_{a}"]).to_numpy(), P.cl.to_numpy()); print(f"  {a}->{b}: {m:+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}]")
ch = pd.read_csv("/scratch/pa2753/f1/preds/test_chains/chains_test.csv"); cm = {r.clip_id: f"{r.track}|{r.chain}" for r in ch.itertuples()}
A = pd.read_csv(W/"anchor_err_by_clip.csv"); A = A[A.region.isin(["start","interior","end","all"])]
print("ANCHORS (all 578 clips; v4m circular) step deltas of clip-mean|e| (m)")
for reg in ("start","interior","end","all"):
    pv = A[A.region==reg].pivot(index="clip", columns="sub", values="mabs").dropna()
    cl = np.array([cm.get(c, "solo|"+c) for c in pv.index])
    s = f"  {reg:9s} n={len(pv)}: "
    for a, b in (("v4a","v4h"),("v4e","v4h"),("v4a","v4l")):
        m, ci = cboot((pv[b]-pv[a]).to_numpy(), cl); s += f"{a}->{b} {m:+.2f} [{ci[0]:+.2f},{ci[1]:+.2f}]  "
    print(s)

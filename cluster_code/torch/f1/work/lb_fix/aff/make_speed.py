# aff candidate: section-14 affine inverse on test-only laps (only==1 clips)
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "/scratch/pa2753/f1/repo/src")
from speed_from_map import resample
OUT = "/scratch/pa2753/f1/work/lb_fix/aff"
z = np.load("/scratch/pa2753/f1/preds/audio_speed/test_speed.npz")
ids, off, split, sp = z["clip_ids"], z["offsets"], z["split"], z["speed"]
lab = pd.read_csv("/scratch/pa2753/f1/work/audio_adapt/labels.csv")
only = set(lab.clip_id[lab["only"] == 1])
pos = {c: i for i, c in enumerate(ids)}
assert all(c in pos and split[pos[c]] == 1 for c in lab.clip_id)
A, B, C, D = 0.985, 4.41, 0.934, 0.57
new = sp.astype(np.float64).copy()
n = 0
for c in only:
    i = pos[c]
    v = new[off[i]:off[i + 1]]
    new[off[i]:off[i + 1]] = np.maximum(A * (v - B) / C + D, 1.0)
    n += 1
print("clips corrected", n)
new16 = new.astype(np.float16)
np.savez(f"{OUT}/test_speed_aff.npz", clip_ids=ids, split=split, offsets=off, speed=new16)
# sanity check vs v4m span
v4m = pd.read_csv("/scratch/pa2753/f1/preds/sub/sub_v4m_anchor.csv").set_index("clip_id")
L = {t: resample("/scratch/pa2753/f1/data", t)[1] for t in v4m.track.unique() if not t.startswith("2025_dutch") and t not in ("2025_miami", "2025_são_paulo")}
rows = []
for c in lab.clip_id[lab["only"] == 1]:
    i = pos[c]
    r = v4m.loc[c]
    span_m = ((r.fraction_end - r.fraction_start) % 1) * L[r.track]
    d0 = sp[off[i]:off[i + 1]].astype(np.float64).sum() * 0.02
    d1 = new16[off[i]:off[i + 1]].astype(np.float64).sum() * 0.02
    rows.append((c, span_m, d0, d1))
R = pd.DataFrame(rows, columns=["clip_id", "span_m", "d0", "d1"])
R["r0"] = R.d0 / R.span_m; R["r1"] = R.d1 / R.span_m
print("only==1 n", len(R))
print("median (sum v dt)/v4m span: before %.4f after %.4f" % (R.r0.median(), R.r1.median()))
print("mean   before %.4f after %.4f" % (R.r0.mean(), R.r1.mean()))
print("p10/p90 before %.4f %.4f after %.4f %.4f" % (R.r0.quantile(.1), R.r0.quantile(.9), R.r1.quantile(.1), R.r1.quantile(.9)))
lab2 = lab[lab["only"] == 0]
R0 = []
for c in lab2.clip_id:
    i = pos[c]; r = v4m.loc[c]
    sm = ((r.fraction_end - r.fraction_start) % 1) * L[r.track]
    R0.append(sp[off[i]:off[i + 1]].astype(np.float64).sum() * 0.02 / sm)
print("only==0 (untouched) median ratio %.4f" % np.median(R0))
# speed stats
a = np.concatenate([sp[off[pos[c]]:off[pos[c]+1]] for c in only]).astype(float)
b = np.concatenate([new16[off[pos[c]]:off[pos[c]+1]] for c in only]).astype(float)
print("sample speed mean before %.2f after %.2f; frac clipped at 1: %.5f" % (a.mean(), b.mean(), (b <= 1.0).mean()))

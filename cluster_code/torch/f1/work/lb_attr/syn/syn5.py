import sys; sys.path.insert(0, "/scratch/pa2753/f1/repo/src")
import numpy as np, pandas as pd
from pathlib import Path
from speed_from_map import resample
R = Path("/scratch/pa2753/f1"); DATA = R / "data"
def load(p):
    z = np.load(p, allow_pickle=True); k = {x: z[x] for x in z.files}
    off = k["offsets"]; sp = k["speed"]
    sc = k["split"] if "split" in k else None
    return {c: (sp[off[i]:off[i+1]].astype(np.float64), (sc[i] if sc is not None else -9)) for i, c in enumerate(k["clip_ids"])}, list(k)
raw, kr = load(R / "preds/audio_speed/test_speed.npz")
ab, ka = load(R / "preds/audio_adapt/adabn/test_speed.npz")
ft, kf = load(R / "preds/audio_adapt/test_speed.npz")
print("keys", kr, ka, kf, len(raw), len(ab), len(ft))
sub = pd.read_csv(R / "preds/sub/sub_v4h_ts.csv").set_index("clip_id")
ov = pd.read_csv(R / "preds/end_stack/overlap_detect.csv"); ex = set(ov[ov.score >= 0.995].clip_id)
an = set(pd.read_csv(R / "work/anchor_v4l/anchor_info_test.csv").clip_id)
ch = pd.read_csv(R / "preds/test_chains/chains_test.csv"); bad = set(an)
for c, g in ch.groupby("chain"):
    if set(g.clip_id) & (ex | an): bad |= set(g.clip_id)
UN = {"2025_dutch", "2025_miami", "2025_são_paulo"}
L = {}
rows = []
for c, r in sub.iterrows():
    if r.track in UN or c not in raw or c not in ab: continue
    if r.track not in L: L[r.track] = resample(DATA, r.track)[1]
    span = ((r.fraction_end - r.fraction_start) % 1) * L[r.track]
    rows.append((c, r.track, "touch" if (c in ex or c in bad) else "only", span, raw[c][0].sum()*0.02, ab[c][0].sum()*0.02, ft[c][0].sum()*0.02 if c in ft else np.nan,
                 raw[c][0].mean(), ab[c][0].mean()))
d = pd.DataFrame(rows, columns=["c", "track", "cls", "span", "Dr", "Da", "Df", "mr", "ma"])
for k in ("Dr", "Da", "Df"):
    d["r_" + k] = 0.995 * d[k] / d.span
g = d.groupby("cls")
print(g[["r_Dr", "r_Da", "r_Df"]].quantile([.25, .5, .75]).unstack(1).round(4).to_string())
o = d[d.cls == "only"]
print("test-only log-ratio sd:", {k: round(float(np.log(o["r_" + k]).std()), 4) for k in ("Dr", "Da", "Df")})
print("per-track median ratio raw / adabn (test-only):")
print(pd.concat([o.groupby("track").r_Dr.median().rename("raw"), o.groupby("track").r_Da.median().rename("adabn")], axis=1).round(3).T.to_string())
# shape difference: correlation between normalised profile of raw vs adabn at QS
QS = np.array([.25, .35, .45, .55, .65, .75])
def prof(v):
    D = np.r_[0, np.cumsum(v)]; t = np.arange(len(D)); return np.interp(QS * t[-1], t, D) / D[-1]
dev = np.array([np.abs(prof(raw[c][0]) - prof(ab[c][0])).mean() for c in o.c.iloc[:2000]])
print("mean |profile diff raw vs adabn| (fraction of clip distance) %.4f, x span ~ metres %.2f" % (dev.mean(), (dev * o.span.iloc[:2000].to_numpy()).mean()))

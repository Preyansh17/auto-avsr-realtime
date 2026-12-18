"""Per seen circuit: along-track shift d (m) of the map fraction axis that best fits true telemetry points
(non-holdout laps), then check on holdout rows: path xy -> map fraction, + d/L, -> xy."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "/scratch/pa2753/f1/repo/src")
from metric import score
from speed_from_map import resample
from submission import track_csv
DATA = Path("/scratch/pa2753/f1/data")
QS = np.array([0.25, 0.35, 0.45, 0.55, 0.65, 0.75])
COLS = [c for k in range(1, 7) for c in (f"x{k}", f"y{k}")]
tr = pd.read_csv(DATA / "train.csv").set_index("clip_id")
fo = pd.read_csv("/scratch/pa2753/f1/repo/splits/folds.csv").set_index("clip_id")
tel = pd.read_csv(DATA / "train_telemetry.csv", usecols=["clip_id", "t_s", "track_fraction", "x_m", "y_m"])
tel["track"] = tel.clip_id.map(tr.track)
ho = pd.read_csv(sys.argv[1], index_col="clip_id")
rng = np.random.default_rng(1)
MAPS, L, D = {}, {}, {}
def mp(t):
    if t not in MAPS:
        m = pd.read_csv(track_csv(DATA, t)); f, xy = m.fraction.to_numpy(), m[["x_m", "y_m"]].to_numpy()
        fd = np.linspace(0, 1, 40001)
        MAPS[t] = (fd, np.c_[np.interp(fd, f, xy[:, 0], period=1), np.interp(fd, f, xy[:, 1], period=1)])
        L[t] = resample(DATA, t)[1]
    return MAPS[t]
def xy_at(t, q):
    fd, xyd = mp(t); q = np.mod(q, 1)
    return np.c_[np.interp(q, fd, xyd[:, 0]), np.interp(q, fd, xyd[:, 1])]
def paths(g):
    tp, fq = {}, {}
    for c, x in g.groupby("clip_id"):
        T = x.t_s.iloc[-1] + 0.02
        u = np.unwrap(x.track_fraction.to_numpy() * 2 * np.pi) / (2 * np.pi)
        fq[c] = np.interp(QS * T, x.t_s, u)
        tp[c] = (np.c_[np.interp(QS * T, x.t_s, x.x_m), np.interp(QS * T, x.t_s, x.y_m)], x[["x_m", "y_m"]].to_numpy())
    return tp, fq
hoset = set(fo.index[fo.fold == -1])
for t in sorted(ho.track.unique()):
    mp(t)
    g = tel[(tel.track == t) & ~tel.clip_id.isin(hoset)]
    ids = rng.choice(g.clip_id.unique(), min(300, g.clip_id.nunique()), replace=False)
    tp, fq = paths(g[g.clip_id.isin(ids)])
    res = {}
    for d in range(-10, 11):
        p = tr.loc[list(fq)][["track", "fraction_start", "fraction_end"]].copy()
        arr = np.array([xy_at(t, fq[c] + d / L[t]).reshape(-1) for c in p.index])
        p[COLS] = arr
        res[d] = score(p, tr, {t: L[t]}, tp)[1].s_path.mean()
    best = max(res, key=res.get)
    D[t] = best if res[best] - res[0] > 0.002 else 0
    print(f"{t}: d=0 {res[0]:.4f} best d {best:+d} {res[best]:.4f} -> use {D[t]:+d}", flush=True)
# holdout check
def proj(t, p, fs, fe):
    fd, xyd = mp(t); w = fe - fs
    base = np.linspace(fs - 0.3 * w - 0.002, fe + 0.3 * w + 0.002, 4000)
    cx = xy_at(t, base)
    return np.array([base[np.argmin(((cx - q) ** 2).sum(1))] for q in p])
h = ho[ho.track.isin(D)].copy()
new = h.copy()
for c, r in h.iterrows():
    d = D[r.track]
    if d == 0: continue
    fe_u = r.fraction_start + (r.fraction_end - r.fraction_start) % 1
    fa = proj(r.track, r[COLS].to_numpy(float).reshape(6, 2), r.fraction_start, fe_u)
    new.loc[c, COLS] = xy_at(r.track, fa + d / L[r.track]).reshape(-1)
tp, _ = paths(tel[tel.clip_id.isin(h.index)])
Lall = {t: L[t] for t in D}
s0, p0 = score(h, tr, Lall, tp); s1, p1 = score(new, tr, Lall, tp)
a = p0.groupby("track")[["s_path", "score"]].mean(); b = p1.groupby("track")[["s_path", "score"]].mean()
print((b - a)[(b - a).score.abs() > 0].round(4).to_string())
print(f"holdout track-wtd score {a.score.mean():.4f} -> {b.score.mean():.4f} ({b.score.mean() - a.score.mean():+.4f}); s_path {a.s_path.mean():.4f} -> {b.s_path.mean():.4f}")
pd.Series(D).to_csv("/scratch/pa2753/f1/preds/end_stack/map_shift.csv", header=["d_m"])

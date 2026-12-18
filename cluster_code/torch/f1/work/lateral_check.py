"""Upper bound check: s_path with true along-track positions placed (a) on the map line, (b) on the median
telemetry line of other laps (per fraction bin), vs true xy."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "/scratch/pa2753/f1/repo/src")
from metric import score
from speed_from_map import resample
from submission import track_csv
DATA = Path("/scratch/pa2753/f1/data")
QS = np.array([0.25, 0.35, 0.45, 0.55, 0.65, 0.75])
tr = pd.read_csv(DATA / "train.csv").set_index("clip_id")
fo = pd.read_csv("/scratch/pa2753/f1/repo/splits/folds.csv").set_index("clip_id")
tel = pd.read_csv(DATA / "train_telemetry.csv", usecols=["clip_id", "t_s", "track_fraction", "x_m", "y_m"])
tel["track"] = tel.clip_id.map(tr.track)
tel["lap"] = tel.clip_id.map(fo.lap_id).astype(str)
rng = np.random.default_rng(0)
rows = []
for t, g in tel.groupby("track"):
    L = resample(DATA, t)[1]
    m = pd.read_csv(track_csv(DATA, t)); f, xy = m.fraction.to_numpy(), m[["x_m", "y_m"]].to_numpy()
    nb = int(L // 1.0)
    b = np.minimum((g.track_fraction.to_numpy() % 1 * nb).astype(int), nb - 1)
    g = g.assign(b=b)
    laps = g.lap.unique()
    # per-lap bin means, then median over laps excluding own lap
    lb = g.groupby(["lap", "b"])[["x_m", "y_m"]].mean()
    clips = rng.choice(g.clip_id.unique(), min(150, g.clip_id.nunique()), replace=False)
    for c in clips:
        x = g[g.clip_id == c]
        T = x.t_s.iloc[-1] + 0.02
        u = np.unwrap(x.track_fraction.to_numpy() * 2 * np.pi) / (2 * np.pi)
        fq = np.interp(QS * T, x.t_s, u) % 1
        txy = np.c_[np.interp(QS * T, x.t_s, x.x_m), np.interp(QS * T, x.t_s, x.y_m)]
        mxy = np.c_[np.interp(fq, f, xy[:, 0], period=1), np.interp(fq, f, xy[:, 1], period=1)]
        own = x.lap.iloc[0]
        oth = lb.drop(index=own, level=0)
        bq = np.minimum((fq * nb).astype(int), nb - 1)
        rl = []
        for k in bq:
            win = oth[oth.index.get_level_values(1).isin(range(k - 1, k + 2))]
            rl.append(win.median().to_numpy() if len(win) else np.full(2, np.nan))
        rl = np.array(rl)
        rl = np.where(np.isfinite(rl), rl, mxy)
        rows.append(dict(clip_id=c, track=t, lat_map=np.linalg.norm(mxy - txy, axis=1).mean(),
                         lat_rl=np.linalg.norm(rl - txy, axis=1).mean(), mxy=mxy, rl=rl, fs=tr.at[c, "fraction_start"], fe=tr.at[c, "fraction_end"]))
    print(t, flush=True)
d = pd.DataFrame(rows).set_index("clip_id")
Ls = {t: resample(DATA, t)[1] for t in d.track.unique()}
tp = {}
g = tel[tel.clip_id.isin(d.index)]
for c, x in g.groupby("clip_id"):
    T = x.t_s.iloc[-1] + 0.02
    tp[c] = (np.c_[np.interp(QS * T, x.t_s, x.x_m), np.interp(QS * T, x.t_s, x.y_m)], x[["x_m", "y_m"]].to_numpy())
for name in ("mxy", "rl"):
    p = pd.DataFrame({"track": d.track, "fraction_start": d.fs, "fraction_end": d.fe}, index=d.index)
    arr = np.stack(d[name].to_numpy())
    for k in range(6):
        p[f"x{k+1}"], p[f"y{k+1}"] = arr[:, k, 0], arr[:, k, 1]
    s, per = score(p, tr, Ls, tp)
    print(name, "s_path mean", per.s_path.mean().round(4), "track-wtd s_path", per.groupby("track").s_path.mean().mean().round(4))
print(d[["lat_map", "lat_rl"]].describe().round(2).to_string())
print(d.groupby("track")[["lat_map", "lat_rl"]].median().round(2).to_string())

"""Seen path shape from optical-flow speed. HGB: Farneback flow grid (+ neighbours in time) -> telemetry speed, trained
on non-holdout train clips (bundle flow_train + flow_geo sim clips); holdout flow from work/flow_seen (read only).
Holdout check: path points = predicted ends (ho_rows_v4e) + interior shape from flow / audio / blends."""
import sys, glob
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
sys.path.insert(0, "/scratch/pa2753/f1/repo/src")
from metric import score
from speed_from_map import resample
from submission import track_csv
R = Path("/scratch/pa2753/f1"); DATA = R / "data"
QS = np.array([0.25, 0.35, 0.45, 0.55, 0.65, 0.75])
COLS = [c for k in range(1, 7) for c in (f"x{k}", f"y{k}")]
tr = pd.read_csv(DATA / "train.csv").set_index("clip_id")
fo = pd.read_csv(R / "repo/splits/folds.csv").set_index("clip_id")
HO = set(fo.index[fo.fold == -1])
ho = pd.read_csv(R / "preds/end_stack/ho_rows_v4e.csv", index_col="clip_id")
def load(p):
    z = np.load(p); o, t, F, ids = z["offsets"], z["t"], z["F"], z["clip_ids"]  # each npz key access decompresses the whole array
    return {c: (t[o[i]:o[i + 1]], F[o[i]:o[i + 1]]) for i, c in enumerate(ids)}
FL = {}
for p in [R / "bundle/flow_train_shard_0.npz", R / "bundle/flow_geo_shard_0.npz"]:
    FL.update({c: v for c, v in load(p).items() if c in tr.index})
FH = {}
for p in sorted(glob.glob(str(R / "work/flow_seen/shard_*.npz"))):
    FH.update({c: v for c, v in load(p).items() if c in HO})
print(f"train flow clips {sum(c not in HO for c in FL)}, holdout flow clips {len(FH)}", flush=True)
def ctx(F):
    F = F.astype(np.float32)
    pv, nx = np.r_[F[:1], F[:-1]], np.r_[F[1:], F[-1:]]
    mag = np.c_[np.abs(F[:, 0::2]).mean(1), np.abs(F[:, 1::2]).mean(1)]
    return np.c_[F, (pv + nx) / 2, mag]
tel = pd.read_csv(DATA / "train_telemetry.csv", usecols=["clip_id", "t_s", "track_fraction", "speed_mps", "x_m", "y_m"])
tel = tel[tel.clip_id.isin(set(FL) | set(FH))]
TS = {c: (g.t_s.to_numpy(), g.speed_mps.to_numpy()) for c, g in tel.groupby("clip_id")}
X, y = [], []
for c, (t, F) in FL.items():
    if c in HO or c not in TS: continue
    X.append(ctx(F)); y.append(np.interp(t, *TS[c]))
X, y = np.concatenate(X), np.concatenate(y)
print("train samples", len(y), flush=True)
m = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.06, max_leaf_nodes=63, l2_regularization=1.0, random_state=0).fit(X, y)
# holdout speed series
z = np.load(R / "preds/audio_speed_ho/test_speed.npz"); o, sp_, spl, cids = z["offsets"], z["speed"], z["split"], z["clip_ids"]
SPA = {c: sp_[o[i]:o[i + 1]].astype(float) for i, c in enumerate(cids) if spl[i] == 0}
L, MAPS = {}, {}
for t in ho.track.unique():
    L[t] = resample(DATA, t)[1]
    mm = pd.read_csv(track_csv(DATA, t)); f, xy = mm.fraction.to_numpy(), mm[["x_m", "y_m"]].to_numpy()
    fd = np.linspace(0, 1, 40001)
    MAPS[t] = (fd, np.c_[np.interp(fd, f, xy[:, 0], period=1), np.interp(fd, f, xy[:, 1], period=1)])
def xy_at(t, q):
    fd, xyd = MAPS[t]; q = np.mod(q, 1)
    return np.c_[np.interp(q, fd, xyd[:, 0]), np.interp(q, fd, xyd[:, 1])]
def prof_series(tt, v, T):
    g = np.arange(0, T + 1e-9, 0.02)
    vv = np.maximum(np.interp(g, tt, v), 1.0)
    D = np.r_[0.0, np.cumsum(vv[:-1] * 0.02)]
    return np.interp(QS * T, g, D) / max(D[-1], 1e-6)
ids = [c for c in ho.index if c in FH and c in SPA and c in TS]
g = tel[tel.clip_id.isin(ids)]
TF, TP = {}, {}
for c, x in g.groupby("clip_id"):
    T = x.t_s.iloc[-1] + 0.02
    u = np.unwrap(x.track_fraction.to_numpy() * 2 * np.pi) / (2 * np.pi)
    TF[c] = (u[0], np.interp(QS * T, x.t_s, u), u[-1])
    TP[c] = (np.c_[np.interp(QS * T, x.t_s, x.x_m), np.interp(QS * T, x.t_s, x.y_m)], x[["x_m", "y_m"]].to_numpy())
SH = {}
err_f, err_a = [], []
for c in ids:
    t, F = FH[c]
    vf = m.predict(ctx(F))
    T = (len(SPA[c]) - 1) * 0.02
    a = SPA[c]; ta = np.arange(len(a)) * 0.02
    tt, vt = TS[c]
    err_f.append(np.median(np.abs(vf - np.interp(t, tt, vt)))); err_a.append(np.median(np.abs(np.interp(t, ta, a) - np.interp(t, tt, vt))))
    SH[c] = dict(flow=prof_series(t, vf, T), audio=prof_series(ta, a, T), true=prof_series(tt, vt, T))
print(f"{len(ids)} holdout clips; per-sample |speed err| med: flow {np.median(err_f):.2f} m/s, audio {np.median(err_a):.2f} m/s", flush=True)
def run(name, shape_fn, ends="pred"):
    out = []
    for c in ids:
        r = ho.loc[c]; t = r.track
        fs_p = r.fraction_start; fe_p = fs_p + (r.fraction_end - fs_p) % 1
        if ends == "true":
            k = np.round(fs_p - TF[c][0]); fs, fe = TF[c][0] + k, TF[c][2] + k
        else:
            fs, fe = fs_p, fe_p
        fa = fs + (fe - fs) * shape_fn(SH[c])
        d = dict(clip_id=c, track=t, fraction_start=r.fraction_start, fraction_end=r.fraction_end)
        p = xy_at(t, fa)
        for j in range(6): d[f"x{j+1}"], d[f"y{j+1}"] = p[j]
        out.append(d)
    p = pd.DataFrame(out).set_index("clip_id")
    s, per = score(p, tr, L, TP)
    print(f"{name:34s} ends={ends}: s_path track-wtd {per.groupby('track').s_path.mean().mean():.4f}", flush=True)
for ends in ("pred", "true"):
    run("audio", lambda s: s["audio"], ends)
    run("flow", lambda s: s["flow"], ends)
    for w in (0.25, 0.5, 0.75):
        run(f"blend flow w{w}", lambda s, w=w: w * s["flow"] + (1 - w) * s["audio"], ends)
    run("telemetry speed (oracle)", lambda s: s["true"], ends)

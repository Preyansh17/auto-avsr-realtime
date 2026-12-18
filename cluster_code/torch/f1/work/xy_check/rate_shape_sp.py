"""Seen path shape: distance driven (speed integral) -> track fraction through a learned per-location rate
g(f) = d(track_fraction * L) / d(distance driven), median over non-holdout train telemetry (2 m bins).
Holdout check with oracle telemetry speed and with holdout audio speed, true and predicted ends."""
import sys, os
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "/scratch/pa2753/f1/repo/src")
from metric import score
from speed_from_map import resample
from submission import track_csv
R = Path("/scratch/pa2753/f1"); DATA = R / "data"
XYG = os.environ.get("XYG") == "1"
QS = np.array([0.25, 0.35, 0.45, 0.55, 0.65, 0.75]); BIN = 2.0
tr = pd.read_csv(DATA / "train.csv").set_index("clip_id")
fo = pd.read_csv(R / "repo/splits/folds.csv").set_index("clip_id")
HO = set(fo.index[fo.fold == -1])
ho = pd.read_csv(R / "preds/end_stack/ho_rows_v4e.csv", index_col="clip_id")
import os; z = np.load(os.environ["SPEED"]); o, sp_, spl, cids = z["offsets"], z["speed"], z["split"], z["clip_ids"]
SPA = {c: sp_[o[i]:o[i + 1]].astype(float) for i, c in enumerate(cids) if spl[i] == 0}
tel = pd.read_csv(DATA / "train_telemetry.csv", usecols=["clip_id", "t_s", "track_fraction", "speed_mps", "x_m", "y_m"])
tel["track"] = tel.clip_id.map(tr.track)
L, MAPS, G = {}, {}, {}
stats = []
for t, gt in tel.groupby("track"):
    L[t] = resample(DATA, t)[1]
    m = pd.read_csv(track_csv(DATA, t)); f, xy = m.fraction.to_numpy(), m[["x_m", "y_m"]].to_numpy()
    fd = np.linspace(0, 1, 40001)
    MAPS[t] = (fd, np.c_[np.interp(fd, f, xy[:, 0], period=1), np.interp(fd, f, xy[:, 1], period=1)])
    g = gt[~gt.clip_id.isin(HO)]
    nb = int(np.ceil(L[t] / BIN)); num = np.zeros(nb); den = np.zeros(nb); rr = []
    for c, x in g.groupby("clip_id"):
        u = np.unwrap(x.track_fraction.to_numpy() * 2 * np.pi) / (2 * np.pi)
        v = x.speed_mps.to_numpy(); dt = np.diff(x.t_s.to_numpy())
        dm = np.diff(u) * L[t]; dd = 0.5 * (v[1:] + v[:-1]) * dt
        if XYG: dd = np.hypot(np.diff(x.x_m.to_numpy()), np.diff(x.y_m.to_numpy()))  # xy displacement per step
        b = np.minimum((np.mod(u[:-1], 1) * nb).astype(int), nb - 1)
        np.add.at(num, b, dm); np.add.at(den, b, dd)
        rr.append(dm.sum() / max(dd.sum(), 1))
    gr = np.where(den > 50, num / np.maximum(den, 1e-6), np.nan)
    gr = pd.Series(gr).interpolate(limit_direction="both").to_numpy()
    k = 5; gr = np.convolve(np.r_[gr[-k:], gr, gr[:k]], np.ones(2 * k + 1) / (2 * k + 1), "same")[k:-k]
    G[t] = gr
    stats.append((t, np.median(rr), np.percentile(gr, 5), np.percentile(gr, 95)))
for s in stats: print(f"{s[0]:22s} clip map-m / driven-m median {s[1]:.4f}; local rate p5 {s[2]:.3f} p95 {s[3]:.3f}")
def xy_at(t, q):
    fd, xyd = MAPS[t]; q = np.mod(q, 1)
    return np.c_[np.interp(q, fd, xyd[:, 0]), np.interp(q, fd, xyd[:, 1])]
def shape_lin(tt, v, T):
    gg = np.arange(0, T + 1e-9, 0.02); vv = np.maximum(np.interp(gg, tt, v), 1.0)
    D = np.r_[0.0, np.cumsum(vv[:-1] * 0.02)]
    return np.interp(QS * T, gg, D) / max(D[-1], 1e-6)
def shape_rate(t, fs, tt, v, T):
    gg = np.arange(0, T + 1e-9, 0.02); vv = np.maximum(np.interp(gg, tt, v), 1.0)
    nb = len(G[t]); f = fs; M = [0.0]
    for i in range(len(gg) - 1):
        r = G[t][min(int(np.mod(f, 1) * nb), nb - 1)]
        dm = r * vv[i] * 0.02; f += dm / L[t]; M.append(M[-1] + dm)
    M = np.array(M)
    return np.interp(QS * T, gg, M) / max(M[-1], 1e-6)
ids = [c for c in ho.index if c in SPA]
g = tel[tel.clip_id.isin(ids)]
TF, TP, TV = {}, {}, {}
for c, x in g.groupby("clip_id"):
    T = x.t_s.iloc[-1] + 0.02
    u = np.unwrap(x.track_fraction.to_numpy() * 2 * np.pi) / (2 * np.pi)
    TF[c] = (u[0], u[-1]); TV[c] = (x.t_s.to_numpy(), x.speed_mps.to_numpy())
    if XYG:
        tt_ = x.t_s.to_numpy(); d_ = np.hypot(np.diff(x.x_m.to_numpy()), np.diff(x.y_m.to_numpy())) / np.maximum(np.diff(tt_), 1e-3)
        vx = np.r_[d_[0], 0.5 * (d_[1:] + d_[:-1]), d_[-1]]; vx = np.convolve(np.r_[[vx[0]] * 2, vx, [vx[-1]] * 2], np.ones(5) / 5, "valid")
        TV[c] = (tt_, vx)
    TP[c] = (np.c_[np.interp(QS * T, x.t_s, x.x_m), np.interp(QS * T, x.t_s, x.y_m)], x[["x_m", "y_m"]].to_numpy())
ids = [c for c in ids if c in TF]
def run(name, kind, ends):
    out = []
    for c in ids:
        r = ho.loc[c]; t = r.track
        fs_p = r.fraction_start; fe_p = fs_p + (r.fraction_end - fs_p) % 1
        if ends == "true":
            k = np.round(fs_p - TF[c][0]); fs, fe = TF[c][0] + k, TF[c][1] + k
        else:
            fs, fe = fs_p, fe_p
        T = (len(SPA[c]) - 1) * 0.02
        if kind.startswith("oracle"): tt, v = TV[c]
        else: tt, v = np.arange(len(SPA[c])) * 0.02, SPA[c]
        sh = shape_rate(t, fs, tt, v, T) if kind.endswith("rate") else shape_lin(tt, v, T)
        fa = fs + (fe - fs) * sh
        d = dict(clip_id=c, track=t, fraction_start=r.fraction_start, fraction_end=r.fraction_end)
        p = xy_at(t, fa)
        for j in range(6): d[f"x{j+1}"], d[f"y{j+1}"] = p[j]
        out.append(d)
    p = pd.DataFrame(out).set_index("clip_id")
    s, per = score(p, tr, L, TP)
    print(f"{name:28s} ends={ends}: s_path track-wtd {per.groupby('track').s_path.mean().mean():.4f}", flush=True)
for ends in ("true", "pred"):
    for kind in ("oracle_lin", "oracle_rate", "audio_lin", "audio_rate"):
        run(kind, kind, ends)

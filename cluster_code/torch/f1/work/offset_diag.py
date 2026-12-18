"""Where does the -9 m unseen offset come from? (1) yaw model timing lag vs telemetry heading rate on sim clips;
(2) per circuit, the along-track shift d (m) of the map fraction axis that best fits true telemetry points."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "/scratch/pa2753/f1/repo/src")
from metric import score
from speed_from_map import resample
from submission import track_csv
DATA = Path("/scratch/pa2753/f1/data"); BD = Path("/scratch/pa2753/f1/bundle")
QS = np.array([0.25, 0.35, 0.45, 0.55, 0.65, 0.75])
SIM = ["2025_hungarian", "2025_singapore", "2025_british", "2025_japanese", "2025_canadian", "2025_bahrain"]
tr = pd.read_csv(DATA / "train.csv").set_index("clip_id")
tel = pd.read_csv(DATA / "train_telemetry.csv", usecols=["clip_id", "t_s", "track_fraction", "heading_deg", "x_m", "y_m", "speed_mps"])
tel["track"] = tel.clip_id.map(tr.track)
# (1) yaw lag
z = np.load(BD / "flow_geo_shard_0.npz"); yaw = np.load("/scratch/pa2753/f1/preds/drive_refs_nz/yaw.npz")["yaw"]
off, tt, cids = z["offsets"], z["t"], z["clip_ids"]
H = {c: (g.t_s.to_numpy(), np.unwrap(np.deg2rad(g.heading_deg.to_numpy()))) for c, g in tel[tel.track.isin(SIM)].groupby("clip_id")}
lags = np.round(np.arange(-0.5, 0.51, 0.05), 2)
for trk in SIM:
    P, Y = [], {l: [] for l in lags}
    for i, c in enumerate(cids):
        if c in H and tr.at[c, "track"] == trk:
            ts, hh = H[c]; ti = tt[off[i]:off[i + 1]]
            P.append(yaw[off[i]:off[i + 1]])
            for l in lags:
                Y[l].append((np.interp(ti + l + 0.1, ts, hh) - np.interp(ti + l - 0.1, ts, hh)) / 0.2)
    P = np.concatenate(P)
    cc = [np.corrcoef(P, np.concatenate(Y[l]))[0, 1] for l in lags]
    print(f"{trk}: yaw corr by lag (truth at t+lag): best lag {lags[int(np.argmax(cc))]:+.2f}s corr {max(cc):.3f}; "
          + " ".join(f"{l:+.2f}:{c:.3f}" for l, c in zip(lags, cc) if abs(l) <= 0.3), flush=True)
# (2) map fraction origin: s_path of map points at true fraction + d/L
rng = np.random.default_rng(0)
for trk in sorted(tel.track.dropna().unique()):
    L = resample(DATA, trk)[1]
    m = pd.read_csv(track_csv(DATA, trk)); f, xy = m.fraction.to_numpy(), m[["x_m", "y_m"]].to_numpy()
    g = tel[tel.track == trk]
    ids = rng.choice(g.clip_id.unique(), min(200, g.clip_id.nunique()), replace=False)
    gg = g[g.clip_id.isin(ids)]
    tp, fq = {}, {}
    for c, x in gg.groupby("clip_id"):
        T = x.t_s.iloc[-1] + 0.02
        u = np.unwrap(x.track_fraction.to_numpy() * 2 * np.pi) / (2 * np.pi)
        fq[c] = np.interp(QS * T, x.t_s, u)
        tp[c] = (np.c_[np.interp(QS * T, x.t_s, x.x_m), np.interp(QS * T, x.t_s, x.y_m)], x[["x_m", "y_m"]].to_numpy())
    res = []
    for d in range(-30, 31, 3):
        p = tr.loc[list(fq)][["track", "fraction_start", "fraction_end"]].copy()
        for c in p.index:
            q = (fq[c] + d / L) % 1
            for k in range(6):
                p.loc[c, f"x{k+1}"], p.loc[c, f"y{k+1}"] = np.interp(q[k], f, xy[:, 0], period=1), np.interp(q[k], f, xy[:, 1], period=1)
        s, per = score(p, tr, {trk: L}, tp)
        res.append((d, per.s_path.mean()))
    best = max(res, key=lambda r: r[1])
    print(f"{trk}{' SIM' if trk in SIM else ''}: s_path at d=0 {dict(res)[0]:.4f}; best d {best[0]:+d} m -> {best[1]:.4f}", flush=True)

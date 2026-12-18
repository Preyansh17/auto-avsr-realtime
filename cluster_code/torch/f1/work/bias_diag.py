import pickle, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "/scratch/pa2753/f1/repo/src")
from speed_from_map import resample
DATA = Path("/scratch/pa2753/f1/data"); P = Path("/scratch/pa2753/f1/preds")
QS = np.array([0.25, 0.35, 0.45, 0.55, 0.65, 0.75])
tr = pd.read_csv(DATA / "train.csv").set_index("clip_id")
tel = pd.read_csv(DATA / "train_telemetry.csv", usecols=["clip_id", "t_s", "track_fraction"])
L = {}
def w(x): return (x + 0.5) % 1 - 0.5
tf = {}
for cid, x in tel.groupby("clip_id"):
    T = x.t_s.iloc[-1] + 0.02
    u = np.unwrap(x.track_fraction.to_numpy() * 2 * np.pi) / (2 * np.pi)
    tf[cid] = np.interp(QS * T, x.t_s, u)
for run in ("drive_refs_nz", "drive_refs_clean"):
    drv = pickle.load(open(P / run / "sim_drive_rows.pkl", "rb"))
    R = pickle.load(open(P / run / "sim_refined_rows.pkl", "rb"))
    for name, rows in (("drive", drv), ("ref r1", R[("aud12_fit", 1)]), ("ref r2", R[("aud12_fit", 2)])):
        out = []
        for g in rows:
            for c, r in g.items():
                t = r["track"]
                if t not in L: L[t] = resample(DATA, t)[1]
                es = w(r["fs"] - tr.at[c, "fraction_start"]) * L[t]
                ee = w(r["fe"] - tr.at[c, "fraction_end"]) * L[t]
                ep = w(np.asarray(r["f6"]) - tf[c]) * L[t]
                sp_p = (r["fe"] - r["fs"]) % 1 * L[t]; sp_t = (tr.at[c, "fraction_end"] - tr.at[c, "fraction_start"]) % 1 * L[t]
                out.append(dict(track=t[5:10], es=es, ee=ee, **{f"p{i}": ep[i] for i in range(6)}, dspan=sp_p - sp_t, rspan=sp_p / sp_t))
        d = pd.DataFrame(out)
        print(f"== {run} {name}: signed medians (m), pred - true")
        print(d.groupby("track").median().round(2).to_string())
        print("ALL", d.drop(columns="track").median().round(2).to_dict())

"""Build the derived per-case row files for the shift-proxy backtest (new files only, under work/proxy/rows)."""
import sys, glob
from pathlib import Path
import numpy as np, pandas as pd
R = Path("/scratch/pa2753/f1"); W = R / "work/proxy"; O = W / "rows"; O.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(R / "repo_b/src"))
from speed_from_map import resample  # noqa
COLS = [c for k in range(1, 7) for c in (f"x{k}", f"y{k}")]; BASE = ["fraction_start", "fraction_end"] + COLS
DATA = R / "data"
def aff1(role):
    out = []
    for d in ("align_seg2full", "align_seg1full", "align_seg4full"):
        x = pd.concat([pd.read_csv(f, usecols=["clip_id", "role", "aff1"]) for f in sorted(glob.glob(str(R / "preds" / d / "align_*.csv")))])
        out.append(x[x.role == role].set_index("clip_id").aff1.rename(d))
    return pd.concat(out, axis=1).mean(1)
ho = pd.read_parquet(R / "bundle/v3_bundle/a1_v3_refine2/holdout.parquet")
if "clip_id" in ho.columns: ho = ho.set_index("clip_id")
a1 = {"ho": ho[["track"] + BASE], "oof": pd.read_csv(R / "bundle/a1_oof_predictions_v2.csv").set_index("clip_id")[["track"] + BASE]}
stk = {"ho": {k: pd.read_csv(W / f"stack/ho_{k}.csv").set_index("clip_id") for k in ("v4r",)},
       "oof": {k: pd.read_csv(W / f"stack/oof_{k}.csv").set_index("clip_id") for k in ("v4r",)}}
pre = {"ho": pd.read_csv(R / "preds/end_stack/ho_rows_v4r1.csv").set_index("clip_id"), "oof": pd.read_csv(R / "preds/end_stack/oof_rows_v4r.csv").set_index("clip_id")}
sp_ho = np.load(R / "preds/audio_speed/test_speed.npz"); sp_oof = np.load(R / "preds/audio_speed/speed_folds.npz")
def dist(z, ids):
    pos = {c: i for i, c in enumerate(z["clip_ids"])}
    return pd.Series({c: z["speed"][z["offsets"][pos[c]]:z["offsets"][pos[c] + 1]].astype(np.float64).sum() * 0.02 * 0.995 for c in ids if c in pos})
for S in ("ho", "oof"):
    ids = a1[S].index
    a1[S].reset_index().to_csv(O / f"{S}_a1.csv", index=False, float_format="%.7f")
    v4r = stk[S]["v4r"].loc[ids]
    # cand_A: v4m path points replaced by the A1 path points (v4a), ends kept
    A = v4r[["track"] + BASE].copy(); A[COLS] = a1[S].loc[ids, COLS].to_numpy()
    A.reset_index().to_csv(O / f"{S}_candA.csv", index=False, float_format="%.7f")
    # cand_B: stack reverted to the pre-stack v4r rows where aff1 < 0.75
    af = aff1(S).reindex(ids)
    B = v4r[["track"] + BASE].copy(); low = (af < 0.75).to_numpy()
    B.loc[low, BASE] = pre[S].loc[ids[low], BASE].to_numpy()
    B.reset_index().to_csv(O / f"{S}_candB.csv", index=False, float_format="%.7f")
    print(S, "candB low-aff1 clips", int(low.sum()), flush=True)
    # v4b: A1 rows, span = 0.6 A1 + 0.4 * 0.995 * audio distance
    D = dist(sp_ho if S == "ho" else sp_oof, ids)
    V = a1[S].copy(); n = 0
    for t, g in V.groupby("track"):
        L = resample(DATA, t)[1]; ii = [c for c in g.index if c in D.index]
        fs, fe = g.loc[ii, "fraction_start"], g.loc[ii, "fraction_end"]
        span = ((fe - fs) % 1) * L
        V.loc[ii, "fraction_end"] = ((fs + (0.6 * span + 0.4 * D.loc[ii].to_numpy()) / L) % 1).to_numpy(); n += len(ii)
    V.reset_index().to_csv(O / f"{S}_v4b.csv", index=False, float_format="%.7f")
    print(S, "v4b rows with audio", n, "of", len(V), flush=True)

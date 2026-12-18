"""Shared helpers for the 'stress' attribution run. Torch: /scratch/pa2753/f1."""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd

R = Path("/scratch/pa2753/f1")
DATA = R / "data"
REPO = R / "repo"
WORK = R / "work/lb_attr/stress"
sys.path.insert(0, str(REPO / "src"))
from metric import score  # noqa: E402
from speed_from_map import resample  # noqa: E402

QS = np.array([0.25, 0.35, 0.45, 0.55, 0.65, 0.75])
COLS = [c for k in range(1, 7) for c in (f"x{k}", f"y{k}")]
BASE = ["track", "fraction_start", "fraction_end"] + COLS
UNSEEN = {"2025_dutch", "2025_miami", "2025_são_paulo"}
SPEED_TEST = R / "preds/audio_speed/test_speed.npz"


def load_npz(p):
    z = np.load(p, allow_pickle=True)
    return {k: z[k] for k in z.files}  # each key decompressed once


def clip_speeds(Z, split=None):
    off, sp = Z["offsets"], Z["speed"]
    return {c: sp[off[i]:off[i + 1]].astype(np.float64) for i, c in enumerate(Z["clip_ids"])
            if split is None or Z["split"][i] == split}


def setup():
    """tr (train.csv), fo (folds), holdout A1 rows h, L per track, true paths tp for the holdout clips, per-clip true mean speed."""
    tr = pd.read_csv(DATA / "train.csv").set_index("clip_id")
    fo = pd.read_csv(REPO / "splits/folds.csv").set_index("clip_id")
    h = pd.read_parquet(R / "bundle/v3_bundle/a1_v3_refine2/holdout.parquet")
    if "clip_id" in h.columns:
        h = h.set_index("clip_id")
    tel = pd.read_csv(DATA / "train_telemetry.csv", usecols=["clip_id", "t_s", "x_m", "y_m", "speed_mps"])
    tel = tel[tel.clip_id.isin(h.index)]
    tp, vm = {}, {}
    for cid, g in tel.groupby("clip_id"):
        T = g.t_s.iloc[-1] + 0.02
        tp[cid] = (np.c_[np.interp(QS * T, g.t_s, g.x_m), np.interp(QS * T, g.t_s, g.y_m)], g[["x_m", "y_m"]].to_numpy())
        vm[cid] = (g.speed_mps.sum(), len(g))
    L = {t: resample(DATA, t)[1] for t in tr.track.unique()}
    return tr, fo, h, L, tp, vm


def lap_key(fo, ids):
    return fo.loc[ids, "lap_id"].astype(int).to_numpy()


def boot_delta(d, track, lap, nb=300, seed=0):
    """d: per-clip score delta; lap-bootstrap (resample laps) of the track-weighted mean. Returns (point, lo95, hi95)."""
    df = pd.DataFrame(dict(d=np.asarray(d, float), track=np.asarray(track), lap=np.asarray(lap)))
    pt = df.groupby("track").d.mean().mean()
    grp = {k: g for k, g in df.groupby("lap")}
    laps = np.array(list(grp))
    rng = np.random.default_rng(seed)
    bs = [pd.concat([grp[l] for l in rng.choice(laps, len(laps))]).groupby("track").d.mean().mean() for _ in range(nb)]
    return pt, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def tw(o):
    """track-weighted mean of a per-clip score frame (score() 2nd return)."""
    return o.groupby("track").score.mean().mean()


def perturb(Z, speeds_fn):
    """Return a copy of npz dict Z where split==0 clips' speed arrays are replaced by speeds_fn(clip_id, v) (float64 -> fp16)."""
    off, sp = Z["offsets"], Z["speed"].copy()
    for i, c in enumerate(Z["clip_ids"]):
        if Z["split"][i] == 0:
            sp[off[i]:off[i + 1]] = speeds_fn(c, sp[off[i]:off[i + 1]].astype(np.float64)).astype(np.float16)
    out = dict(Z)
    out["speed"] = sp
    return out

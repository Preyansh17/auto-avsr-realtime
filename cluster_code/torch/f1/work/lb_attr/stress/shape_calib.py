import sys; sys.path.insert(0, "/scratch/pa2753/f1/work/lb_attr/stress")
"""Audio-shape quality: residual sd (m) of the six path points about the audio-profile line (end_stack feature fr_sd), holdout vs test.
Optionally pass npz paths of perturbed holdout audio to evaluate on them."""
import json
from common import *

tr, fo, h, L, tp, vm = setup()
Z = load_npz(SPEED_TEST)
spd0, spd1 = clip_speeds(Z, 0), clip_speeds(Z, 1)
MAPS = {}
def mp(t):
    if t not in MAPS:
        m = pd.read_csv(DATA / "tracks" / f"{t}.csv") if False else None
    return MAPS.get(t)
from submission import track_csv
def mp(t):
    if t not in MAPS:
        m = pd.read_csv(track_csv(DATA, t))
        f, xy = m.fraction.to_numpy(), m[["x_m", "y_m"]].to_numpy()
        fd = np.linspace(0, 1, 20001)
        MAPS[t] = (fd, np.c_[np.interp(fd, f, xy[:, 0], period=1), np.interp(fd, f, xy[:, 1], period=1)])
    return MAPS[t]
def proj(t, p, fs, fe):
    fd, xyd = mp(t)
    w = fe - fs
    base = np.linspace(fs - 0.3 * w - 0.002, fe + 0.3 * w + 0.002, 3000)
    c = np.mod(base, 1)
    cx = np.c_[np.interp(c, fd, xyd[:, 0]), np.interp(c, fd, xyd[:, 1])]
    return np.array([base[np.argmin(((cx - q) ** 2).sum(1))] for q in p])
def prof(v):
    tt = np.arange(len(v) + 1) * 0.02
    D = np.r_[0.0, np.cumsum(v) * 0.02]
    return np.interp(QS * tt[-1], tt, D) / max(D[-1], 1e-6)
def frsd(t, fs, fe, fa, a):
    fe_u = fs + (fe - fs) % 1
    pr = prof(a)
    x, y = np.r_[0.0, pr, 1.0], np.r_[fs, fa, fe_u]
    c1, c0 = np.polyfit(x, y, 1)
    res = (y - (c0 + c1 * x)) * L[t]
    return res[1:-1].std(), c1 * L[t] / max((fe_u - fs) * L[t], 1)
def stats(name, tracks_, fs_, fe_, fas, spds):
    out = np.array([frsd(t, a, b, f, s) for t, a, b, f, s in zip(tracks_, fs_, fe_, fas, spds)])
    sd, c1 = out[:, 0], out[:, 1]
    print(f"{name:42s} n={len(sd):5d} fr_sd median {np.median(sd):6.2f} mean {sd.mean():6.2f} q25/q75 {np.percentile(sd,25):5.2f}/{np.percentile(sd,75):5.2f} | c1 median {np.median(c1):.4f} IQR {np.percentile(c1,25):.4f}-{np.percentile(c1,75):.4f}", flush=True)
    return dict(n=len(sd), med=float(np.median(sd)), mean=float(sd.mean()), q25=float(np.percentile(sd, 25)), q75=float(np.percentile(sd, 75)), c1_med=float(np.median(c1)), c1_iqr=float(np.percentile(c1,75)-np.percentile(c1,25)))

res = {}
ids = [c for c in h.index if c in spd0 and h.at[c, "track"] not in UNSEEN]
hh = h.loc[ids]
fa_h = [np.array([r[f"f{int(q*100)}"] for q in QS], float) for _, r in hh.iterrows()]
fa_h = [f_ + ((f_ - r.fraction_start + 0.5) % 1 - 0.5 - (f_ - r.fraction_start)) if False else f_ for f_, (_, r) in zip(fa_h, hh.iterrows())]
def unwrap_near(f, ref):
    return ref + ((np.asarray(f) - ref + 0.5) % 1 - 0.5)
fa_h = [unwrap_near(f_, r.fraction_start) for f_, (_, r) in zip(fa_h, hh.iterrows())]
res["holdout_A1"] = stats("holdout A1 REFINE=2 (clean audio)", hh.track, hh.fraction_start, hh.fraction_end, fa_h, [spd0[c] for c in ids])
# holdout truth path fractions (audio shape error alone)
tel = pd.read_csv(DATA / "train_telemetry.csv", usecols=["clip_id", "t_s", "track_fraction"])
tel = tel[tel.clip_id.isin(ids)]
fa_t = {}
for cid, g in tel.groupby("clip_id"):
    T = g.t_s.iloc[-1] + 0.02
    u = np.unwrap(g.track_fraction.to_numpy() * 2 * np.pi) / (2 * np.pi)
    fa_t[cid] = np.interp(QS * T, g.t_s, u)
okt = [c for c in ids if c in fa_t]
trt = tr.loc[okt]
res["holdout_TRUE"] = stats("holdout TRUE points/ends (clean audio): audio-only", trt.track, trt.fraction_start, trt.fraction_start + (trt.fraction_end - trt.fraction_start) % 1, [fa_t[c] for c in okt], [spd0[c] for c in okt])
# test side
sub = pd.read_csv(R / "preds/sub/sub_v4c_drive_refine.csv").set_index("clip_id")
sub = sub[~sub.track.isin(UNSEEN)]
ch = pd.read_csv(R / "preds/test_chains/chains_test.csv"); ov = pd.read_csv(R / "preds/end_stack/overlap_detect.csv")
exact = set(ov.clip_id[ov.score >= 0.995]); tchain = set(ch.chain[ch.clip_id.isin(exact)])
touch = set(ch.clip_id[ch.chain.isin(tchain)]) | exact
tid = [c for c in sub.index if c in spd1]
sb = sub.loc[tid]
fa_te = [proj(r.track, r[COLS].to_numpy(float).reshape(6, 2), r.fraction_start, r.fraction_start + (r.fraction_end - r.fraction_start) % 1) for _, r in sb.iterrows()]
is_t = np.array([c in touch for c in tid]); is_x = np.array([c in exact for c in tid])
def sel(m):
    return [i for i in range(len(tid)) if m[i]]
for nm, m in (("test-only laps (A1 rows v4c, test audio)", ~is_t), ("test touching-train clips excl. exact", is_t & ~is_x), ("test exact-footage 638 (labels ~truth: audio-only)", is_x)):
    ii = sel(m)
    res[nm] = stats(nm, sb.track.iloc[ii], sb.fraction_start.iloc[ii], sb.fraction_end.iloc[ii], [fa_te[i] for i in ii], [spd1[tid[i]] for i in ii])
# holdout A1 rows again but with the proj() path for parity with the test pipeline
fa_h2 = [proj(r.track, r[COLS].to_numpy(float).reshape(6, 2), r.fraction_start, r.fraction_start + (r.fraction_end - r.fraction_start) % 1) for _, r in hh.iterrows()]
res["holdout_A1_proj"] = stats("holdout A1 via proj() (parity with test)", hh.track, hh.fraction_start, hh.fraction_end, fa_h2, [spd0[c] for c in ids])
for p in sys.argv[1:]:
    nm, path = p.split("=")
    Zp = load_npz(path); sp = clip_speeds(Zp, 0)
    res[nm + "_A1"] = stats(f"holdout A1 + {nm}", hh.track, hh.fraction_start, hh.fraction_end, fa_h2, [sp[c] for c in ids])
    res[nm + "_TRUE"] = stats(f"holdout TRUE + {nm}", trt.track, trt.fraction_start, trt.fraction_start + (trt.fraction_end - trt.fraction_start) % 1, [fa_t[c] for c in okt], [sp[c] for c in okt])
json.dump(res, open(WORK / "shape_calib.json", "w"), indent=1)

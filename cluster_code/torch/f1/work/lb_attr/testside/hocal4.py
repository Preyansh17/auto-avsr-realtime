import sys, pickle
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "/scratch/pa2753/f1/repo/src")
from submission import track_csv
ROOT = Path("/scratch/pa2753/f1"); W = ROOT/"work/lb_attr/testside"
QS = np.array([0.25,0.35,0.45,0.55,0.65,0.75]); wrap = lambda x: (x + 0.5) % 1.0 - 0.5
tr = pd.read_csv(ROOT/"data/train.csv").set_index("clip_id")
fo = pd.read_csv(ROOT/"repo/splits/folds.csv").set_index("clip_id")
tel = pd.read_csv(ROOT/"data/train_telemetry.csv", usecols=["clip_id","t_s","track_fraction"])
a1 = pd.read_parquet(ROOT/"bundle/v3_bundle/a1_v3_refine2/holdout.parquet")
if "clip_id" in a1.columns: a1 = a1.set_index("clip_id")
SRC = {"A1(v4a-proxy)": a1, "v4e": pd.read_csv(ROOT/"preds/end_stack/ho_rows_v4e.csv").set_index("clip_id"),
       "v4h(stack)": pd.read_csv(W/"ho_stack_v4h.csv").set_index("clip_id"),
       "v4r1(RATE)": pd.read_csv(ROOT/"preds/end_stack/ho_rows_v4r1.csv").set_index("clip_id"),
       "v4l(RATE+stack)": pd.read_csv(W/"ho_stack_v4r.csv").set_index("clip_id")}
ids = sorted(set.intersection(*[set(s.index) for s in SRC.values()]) & set(fo.index[fo.fold == -1]))
print("holdout clips", len(ids), "T vs n check: duration range", tr.duration_s.loc[ids].min(), tr.duration_s.loc[ids].max())
MAP = {}
def mapxy(t):
    if t not in MAP:
        m = pd.read_csv(track_csv(ROOT/"data", t)).sort_values("fraction")
        f = np.r_[m.fraction.to_numpy(), 1.0 + m.fraction.iloc[0]]
        xy = np.r_[m[["x_m","y_m"]].to_numpy(), m[["x_m","y_m"]].to_numpy()[:1]]
        MAP[t] = (f, xy, np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())
    return MAP[t]
def project(t, pts):
    f, xy, _ = mapxy(t); a, b = xy[:-1], xy[1:]; d = b - a; out = []
    for p in pts:
        u = np.clip(((p - a) * d).sum(1) / ((d * d).sum(1) + 1e-12), 0, 1)
        e = np.linalg.norm(a + u[:, None] * d - p, axis=1); k = e.argmin()
        out.append(f[k] + u[k] * (f[k+1] - f[k]))
    return np.mod(np.array(out), 1.0)
TEL = {c: g for c, g in tel[tel.clip_id.isin(ids)].groupby("clip_id")}
K = {s: {} for s in SRC}
for c in ids:
    t = tr.at[c, "track"]
    for s, df in SRC.items():
        r = df.loc[c]
        P = np.c_[[r[f"x{k}"] for k in range(1,7)], [r[f"y{k}"] for k in range(1,7)]]
        pf = project(t, P); f = [r.fraction_start]
        for k in range(6): f.append(f[-1] + wrap(pf[k] - f[-1]))
        f.append(f[-1] + wrap(r.fraction_end - f[-1])); K[s][c] = np.array(f)
def curve(s, c, t):
    T = tr.at[c, "duration_s"]; return np.interp(t, np.r_[0, QS * T, T], K[s][c])
def truth(c):
    g = TEL[c]; u = np.unwrap(g.track_fraction.to_numpy() * 2 * np.pi) / (2 * np.pi)
    return g.t_s.to_numpy(), np.maximum.accumulate(u)
# ---- single-clip along-track error by region (times grid 0.1 s, like anchors)
rows = []
for c in ids:
    t = tr.at[c, "track"]; Lm = mapxy(t)[2]; T = tr.at[c, "duration_s"]; ts, u = truth(c)
    tq = np.arange(0, T, 0.1); ft = np.interp(tq, ts, u)
    reg = np.where(tq < 0.15*T, "start", np.where(tq > 0.85*T, "end", "interior"))
    for s in SRC:
        e = wrap(ft - curve(s, c, tq)) * Lm
        for r_ in ("start","interior","end","all"):
            m = np.ones(len(tq), bool) if r_ == "all" else reg == r_
            rows.append(dict(src=s, clip=c, track=t, lap=fo.at[c,"lap_id"], region=r_, mabs=np.abs(e[m]).mean(), signed=e[m].mean()))
S1 = pd.DataFrame(rows); S1.to_csv(W/"holdout_single.csv", index=False)
# ---- pairs on the same lap
rng = np.random.default_rng(0)
lap = {c: f"{tr.at[c,'track']}|{fo.at[c,'lap_id']}" for c in ids}
byl = {}
for c in ids: byl.setdefault(lap[c], []).append(c)
pr = []
for lp, cs in byl.items():
    cand = [(a, b) for i, a in enumerate(cs) for b in cs[i+1:]]
    rng.shuffle(cand); got = 0
    for a, b in cand:
        ta_, ua = truth(a); tb_, ub = truth(b)
        ub = ub + np.round(np.median(ua) - np.median(ub))
        lo, hi = max(ua.min(), ub.min()), min(ua.max(), ub.max())
        if hi <= lo: continue
        Lm = mapxy(tr.at[a, "track"])[2]
        fa_t = np.interp([lo, hi], ua, ta_); dur = fa_t[1] - fa_t[0]
        if dur < 2.0: continue
        f = np.linspace(lo, hi, max(int(dur / 0.2), 5))
        # robust inverse (ua, ub nondecreasing; ties fine for interp)
        tA, tB = np.interp(f, ua, ta_), np.interp(f, ub, tb_)
        row = dict(lap=lp, track=tr.at[a, "track"], ov_s=dur)
        for s in SRC:
            dd = wrap(curve(s, a, tA) - curve(s, b, tB)) * Lm
            row[f"mean_{s}"] = np.abs(dd).mean(); row[f"sg_{s}"] = dd.mean()
        pr.append(row); got += 1
        if got >= 60: break
HP = pd.DataFrame(pr); HP.to_csv(W/"holdout_pairs.csv", index=False)
print("holdout pairs", len(HP), "laps", HP.lap.nunique(), "overlap median s", HP.ov_s.median())
# ---- stats with lap bootstrap
def boot(V, cl, B=2000):
    V = np.asarray(V, float); ucl, inv = np.unique(cl, return_inverse=True); C = len(ucl)
    S = np.zeros((C, V.shape[1])); Cn = np.zeros(C); np.add.at(S, inv, V); np.add.at(Cn, inv, 1)
    m0 = S.sum(0) / Cn.sum(); out = []
    for _ in range(B):
        w = np.bincount(rng.integers(0, C, C), minlength=C).astype(float); out.append((w @ S) / (w @ Cn))
    return m0, np.percentile(out, [2.5, 97.5], axis=0)
names = list(SRC)
print("\n=== holdout pairs (same lap, matched positions; truth-defined): mean|d| (m)")
for s in names: print(f"  {s:14s} mean|d| {HP[f'mean_{s}'].mean():.2f}   mean|signed offset| {np.abs(HP[f'sg_{s}']).mean():.2f}")
for a, b in (("A1(v4a-proxy)","v4e"), ("v4e","v4h(stack)"), ("v4h(stack)","v4l(RATE+stack)"), ("A1(v4a-proxy)","v4h(stack)"), ("A1(v4a-proxy)","v4l(RATE+stack)")):
    m, ci = boot((HP[f"mean_{b}"] - HP[f"mean_{a}"]).to_numpy()[:, None], HP.lap.to_numpy())
    print(f"  d mean|d| {a}->{b}: {m[0]:+.3f} [{ci[0,0]:+.3f},{ci[1,0]:+.3f}] m (clusters = laps)")
print("\n=== holdout single-clip along-track |e| at times (0.1 s grid), region means over clips (m)")
for r_ in ("start","interior","end","all"):
    P = S1[S1.region == r_].pivot(index="clip", columns="src", values="mabs")
    lp = np.array([lap[c] for c in P.index])
    print(f" region {r_:9s} clips {len(P)}: " + "  ".join(f"{s} {P[s].mean():.2f}" for s in names))
    for a, b in (("A1(v4a-proxy)","v4e"), ("v4e","v4h(stack)"), ("v4h(stack)","v4l(RATE+stack)"), ("A1(v4a-proxy)","v4h(stack)"), ("A1(v4a-proxy)","v4l(RATE+stack)")):
        m, ci = boot((P[b] - P[a]).to_numpy()[:, None], lp)
        print(f"     d|e| {a}->{b}: {m[0]:+.3f} [{ci[0,0]:+.3f},{ci[1,0]:+.3f}]")
# ---- boundary events on holdout pairs (same definition as test: overlap boundaries = clip start/end)
rows = []
rng2 = np.random.default_rng(1)
for lp, cs in byl.items():
    cand = [(a, b) for i, a in enumerate(cs) for b in cs[i+1:]]
    rng2.shuffle(cand); got = 0
    for a, b in cand:
        ta_, ua = truth(a); tb_, ub = truth(b)
        ub = ub + np.round(np.median(ua) - np.median(ub))
        lo, hi = max(ua.min(), ub.min()), min(ua.max(), ub.max())
        if hi <= lo: continue
        Lm = mapxy(tr.at[a, "track"])[2]
        fa_t = np.interp([lo, hi], ua, ta_)
        if fa_t[1] - fa_t[0] < 2.0: continue
        tA, tB = np.interp([lo, hi], ua, ta_), np.interp([lo, hi], ub, tb_)
        row = dict(lap=lp, track=tr.at[a, "track"])
        for s in SRC:
            dl = wrap(curve(s, a, tA[0]) - curve(s, b, tB[0])) * Lm
            dh = wrap(curve(s, a, tA[1]) - curve(s, b, tB[1])) * Lm
            row[f"lo_{s}"], row[f"hi_{s}"], row[f"sp_{s}"] = abs(dl), abs(dh), abs(dh - dl)
        rows.append(row); got += 1
        if got >= 60: break
HB = pd.DataFrame(rows)
print("\n=== HOLDOUT boundary events: pairs", len(HB), "laps", HB.lap.nunique())
for kind, lab in (("lo","start-boundary |d|"), ("hi","end-boundary |d|"), ("sp","|d_hi-d_lo|")):
    print(f"  {lab}: " + "  ".join(f"{s} {HB[f'{kind}_{s}'].mean():.2f}" for s in names))
    for a, b in (("A1(v4a-proxy)","v4e"), ("v4e","v4h(stack)"), ("v4h(stack)","v4l(RATE+stack)"), ("A1(v4a-proxy)","v4h(stack)"), ("A1(v4a-proxy)","v4l(RATE+stack)")):
        m, ci = boot((HB[f"{kind}_{b}"] - HB[f"{kind}_{a}"]).to_numpy()[:, None], HB.lap.to_numpy())
        print(f"     {a}->{b}: {m[0]:+.3f} [{ci[0,0]:+.3f},{ci[1,0]:+.3f}]")

# ---- oriented boundary events + per-track on holdout
rows = []; rng3 = np.random.default_rng(1)
for lp, cs in byl.items():
    cand = [(a, b) for i, a in enumerate(cs) for b in cs[i+1:]]
    rng3.shuffle(cand); got = 0
    for a, b in cand:
        ta_, ua = truth(a); tb_, ub = truth(b)
        ub = ub + np.round(np.median(ua) - np.median(ub))
        lo, hi = max(ua.min(), ub.min()), min(ua.max(), ub.max())
        if hi <= lo: continue
        Lm = mapxy(tr.at[a, "track"])[2]
        if np.interp(hi, ua, ta_) - np.interp(lo, ua, ta_) < 2.0: continue
        tA, tB = np.interp([lo, hi], ua, ta_), np.interp([lo, hi], ub, tb_)
        sl = 1.0 if ua.min() >= ub.min() else -1.0; sh = 1.0 if ua.max() <= ub.max() else -1.0
        row = dict(lap=lp, track=tr.at[a, "track"])
        for s in SRC:
            row[f"os_{s}"] = wrap(curve(s, a, tA[0]) - curve(s, b, tB[0])) * Lm * sl
            row[f"oe_{s}"] = wrap(curve(s, a, tA[1]) - curve(s, b, tB[1])) * Lm * sh
        rows.append(row); got += 1
        if got >= 60: break
HO_ = pd.DataFrame(rows); HO_.to_csv(W/"holdout_boundary_oriented.csv", index=False)
print("\n=== HOLDOUT oriented boundary events (same sign convention as test): pairs", len(HO_))
for kind in ("os", "oe"):
    print(" ", kind, "mean:   " + "  ".join(f"{s} {HO_[f'{kind}_{s}'].mean():+.2f}" for s in names))
    print(" ", kind, "median: " + "  ".join(f"{s} {HO_[f'{kind}_{s}'].median():+.2f}" for s in names))
    for a, b in (("A1(v4a-proxy)","v4e"), ("v4e","v4h(stack)"), ("A1(v4a-proxy)","v4h(stack)")):
        m, ci = boot((HO_[f"{kind}_{b}"] - HO_[f"{kind}_{a}"]).to_numpy()[:, None], HO_.lap.to_numpy())
        print(f"     d mean {a}->{b}: {m[0]:+.3f} [{ci[0,0]:+.3f},{ci[1,0]:+.3f}]")
g = HO_.assign(**{f"ae_{s}": HO_[f"oe_{s}"].abs() for s in names}).groupby("track")
T = pd.concat([g[[f"ae_{s}" for s in ("A1(v4a-proxy)","v4e","v4h(stack)")]].mean(), g[[f"oe_{s}" for s in ("A1(v4a-proxy)","v4e","v4h(stack)")]].mean(), g.size().rename("n")], axis=1)
T["d_abs_A1_v4e"] = T["ae_v4e"] - T["ae_A1(v4a-proxy)"]; T["d_or_A1_v4e"] = T["oe_v4e"] - T["oe_A1(v4a-proxy)"]
print(T[["n", "d_abs_A1_v4e", "d_or_A1_v4e"]].round(2).to_string())

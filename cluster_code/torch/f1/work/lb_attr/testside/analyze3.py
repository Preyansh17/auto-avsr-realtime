import sys, pickle
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "/scratch/pa2753/f1/repo/src")
from metric import path_error
from submission import track_csv
ROOT = Path("/scratch/pa2753/f1"); W = ROOT/"work/lb_attr/testside"
d = pickle.load(open(W/"prep.pkl", "rb"))
ids, N, track, L, R, A, QS = d["ids"], d["n"], d["track"], d["L"], d["res"], d["A"], d["QS"]
ix = {c: i for i, c in enumerate(ids)}
SUBS = list(R)
wrap = lambda x: (x + 0.5) % 1.0 - 0.5
pairs = pd.read_csv(ROOT/"preds/test_chains/pairs_test.csv"); chains = pd.read_csv(ROOT/"preds/test_chains/chains_test.csv")
ov = pd.read_csv(ROOT/"preds/end_stack/overlap_detect.csv").set_index("clip_id")
E = set(ov.index[ov.score >= 0.995])
blend = set(pd.read_csv(ROOT/"work/anchor_v4l/anchor_info_test.csv").clip_id)
print("exact (overlap>=0.995):", len(E), " v4m blended anchored rows:", len(blend), " anchor clips:", len(A["clip_ids"]))
# map helpers
MAP = {}
def mapxy(t):
    if t not in MAP:
        m = pd.read_csv(track_csv(ROOT/"data", t)).sort_values("fraction")
        f = np.r_[m.fraction.to_numpy(), 1.0 + m.fraction.iloc[0]]
        xy = np.r_[m[["x_m","y_m"]].to_numpy(), m[["x_m","y_m"]].to_numpy()[:1]]
        MAP[t] = (f, xy)
    return MAP[t]
def at(t, fr):
    f, xy = mapxy(t); fr = np.mod(fr - f[0], 1.0) + f[0]
    return np.c_[np.interp(fr, f, xy[:,0]), np.interp(fr, f, xy[:,1])]
def curve(s, i, t):
    T = N[ids[i]] / 50.0
    return np.interp(t, np.r_[0, QS * T, T], R[s]["K"][i])
# cluster ids: chain id (track-qualified) else singleton
cmap = {(r.clip_id): f"{r.track}|{r.chain}" for r in chains.itertuples()}
chain_has_E = chains.assign(E=chains.clip_id.isin(E)).groupby(["track","chain"]).E.any()
anc_set = set(A["clip_ids"])
chain_has_A = chains.assign(A=chains.clip_id.isin(anc_set)).groupby(["track","chain"]).A.any()
# ---------- sanity: do exact clips have identical rows across submissions?
Ei = [ix[c] for c in E if c in ix]
print("exact clips in prep:", len(Ei))
for s in SUBS: print(" ", s, "exact rows == v4m:", int(np.sum(np.abs(R[s]["K"][Ei] - R["v4m"]["K"][Ei]).max(1) < 1e-9)) if Ei else 0)
# ---------- bootstrap helper
rng = np.random.default_rng(0)
def boot(V, cl, tr, B=2000):
    """V (units, m). cluster resampling. returns dict of pooled mean/CI and track-weighted mean/CI per column."""
    V = np.asarray(V, float); V = V[:, None] if V.ndim == 1 else V
    ucl, inv = np.unique(cl, return_inverse=True); C = len(ucl)
    ctrack = np.empty(C, object); ctrack[inv] = tr
    S = np.zeros((C, V.shape[1])); Cn = np.zeros(C); np.add.at(S, inv, V); np.add.at(Cn, inv, 1)
    tks = sorted(set(ctrack)); TM = np.array([[ct == t for t in tks] for ct in ctrack], float)  # C x T
    def stats(w):
        pooled = (w @ S) / (w @ Cn)[:, None] if w.ndim == 1 else None
        return pooled
    def one(w):
        pooled = (w @ S) / (w @ Cn)
        num = (w[:, None] * TM).T @ S      # T x m
        den = (w * Cn) @ TM if False else (TM * (w * Cn)[:, None]).sum(0)
        ok = den > 0
        tw = (num[ok] / den[ok][:, None]).mean(0)
        return pooled, tw
    p0, t0 = one(np.ones(C))
    ps, ts = [], []
    for _ in range(B):
        w = np.bincount(rng.integers(0, C, C), minlength=C).astype(float)
        p, t = one(w); ps.append(p); ts.append(t)
    ps, ts = np.array(ps), np.array(ts)
    q = lambda a: np.percentile(a, [2.5, 97.5], axis=0)
    return dict(pool=p0, pool_ci=q(ps), tw=t0, tw_ci=q(ts), nclu=C, n=len(V))
def fmt(m, ci): return f"{m:+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}]"
STEPS = [("v4a","v4c"),("v4c","v4e"),("v4e","v4g"),("v4g","v4h"),("v4h","v4l"),("v4l","v4m"),("v4a","v4m"),("v4a","v4b")]
STEPS = [("v4a","v4e"),("v4e","v4h"),("v4h","v4l"),("v4a","v4h"),("v4a","v4l"),("v4a","v4b")]
pe = pairs.clip_a.isin(E) | pairs.clip_b.isin(E)
cK = np.array([chain_has_A[(k.split("|")[0], int(k.split("|")[1]))] | chain_has_E[(k.split("|")[0], int(k.split("|")[1]))] for k in [cmap.get(a) for a in pairs.clip_a]])
rows = []
for k, r_ in enumerate(pairs.itertuples()):
    if pe.iloc[k] or cK[k]: continue          # test-only chains only
    ia, ib = ix[r_.clip_a], ix[r_.clip_b]; na, nb = N[r_.clip_a], N[r_.clip_b]; off = r_.offset
    lo, hi = max(0, -off), min(na, nb - off)
    if hi - lo < 20: continue
    t = track[ia]; sl = 1.0 if off >= 0 else -1.0; sh = 1.0 if na <= nb - off else -1.0
    row = dict(track=t, cl=cmap[r_.clip_a], clip_s=r_.clip_a if off >= 0 else r_.clip_b, clip_e=r_.clip_a if sh > 0 else r_.clip_b)
    for s in SUBS:
        dl = wrap(curve(s, ia, lo / 50.0) - curve(s, ib, (lo + off) / 50.0)) * L[t] * sl
        dh = wrap(curve(s, ia, hi / 50.0) - curve(s, ib, (hi + off) / 50.0)) * L[t] * sh
        row[f"os_{s}"], row[f"oe_{s}"] = dl, dh      # oriented: boundary clip minus other clip; >0 = boundary clip's position ahead
    rows.append(row)
PO = pd.DataFrame(rows); PO.to_csv(W/"pair_boundary_oriented_testonly.csv", index=False)
print("test-only pairs", len(PO))
print("oriented signed mean (m) [start-boundary clip minus other; >0 = start/end too far ahead]; and median")
for kind in ("os", "oe"):
    print(" ", kind, "mean:   " + "  ".join(f"{s} {PO[f'{kind}_{s}'].mean():+.2f}" for s in SUBS))
    print(" ", kind, "median: " + "  ".join(f"{s} {PO[f'{kind}_{s}'].median():+.2f}" for s in SUBS))
    bs = boot(np.c_[[PO[f"{kind}_{b}"].values - PO[f"{kind}_{a}"].values for a, b in STEPS]].T, PO.cl.values, PO.track.values)
    print("     d mean: " + "; ".join(f"{a}->{b} {bs['pool'][k_]:+.2f} [{bs['pool_ci'][0,k_]:+.2f},{bs['pool_ci'][1,k_]:+.2f}]" for k_, (a, b) in enumerate(STEPS)))
print("\nper-track test-only: end-boundary mean|d| (v4a, v4e, v4h) and oriented mean (v4a, v4e, v4h); n")
g = PO.assign(**{f"ae_{s}": PO[f"oe_{s}"].abs() for s in SUBS}).groupby("track")
T = pd.concat([g[[f"ae_{s}" for s in ("v4a","v4e","v4h")]].mean(), g[[f"oe_{s}" for s in ("v4a","v4e","v4h")]].mean(), g.size().rename("n")], axis=1)
T["d_abs_v4a_v4e"] = T.ae_v4e - T.ae_v4a; T["d_or_v4a_v4e"] = T.oe_v4e - T.oe_v4a
print(T.round(2).to_string())
# clip-level mean audio speed proxy: mean speed = L*span/T_s per v4h row => correlate per-track
sp = {}
for t_ in set(track):
    ii = [i for i in range(len(ids)) if track[i] == t_]
    sp[t_] = np.mean([ (R["v4h"]["K"][i][-1] - R["v4h"]["K"][i][0]) * L[t_] / (N[ids[i]] / 50.0) for i in ii])
T["mean_speed_v4h"] = pd.Series(sp)
print("corr(per-track mean speed, d_or_v4a_v4e) =", round(float(np.corrcoef(T.mean_speed_v4h, T.d_or_v4a_v4e)[0,1]),3), " corr with d_abs:", round(float(np.corrcoef(T.mean_speed_v4h, T.d_abs_v4a_v4e)[0,1]),3))
print(T[["mean_speed_v4h","d_abs_v4a_v4e","d_or_v4a_v4e"]].sort_values("mean_speed_v4h").round(2).to_string())

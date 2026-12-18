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

# =========================== (a) anchors
print("\n================ (a) ANCHORS (578 clips, partial overlap with train footage; truth = train telemetry fraction at anchor frames) ================")
o = A["offsets"]; rows = []; knots = []
for j, c in enumerate(A["clip_ids"]):
    i = ix[c]; t = track[i]; Lm = L[t]; T = N[c] / 50.0
    tq, fa = A["tq"][o[j]:o[j+1]], A["fa"][o[j]:o[j+1]]
    order = np.argsort(tq); tq, fa = tq[order], fa[order]
    reg = np.where(tq < 0.15 * T, "start", np.where(tq > 0.85 * T, "end", "interior"))
    for s in SUBS:
        e = wrap(fa - curve(s, i, tq)) * Lm
        for r_ in ("start", "interior", "end", "all"):
            m = np.ones(len(tq), bool) if r_ == "all" else reg == r_
            if m.any():
                rows.append(dict(sub=s, clip=c, track=t, region=r_, mabs=np.abs(e[m]).mean(), medabs=np.median(np.abs(e[m])),
                                 signed=e[m].mean(), n=int(m.sum()), blend=c in blend, span_frac=(tq.max()-tq.min())/T))
    # knot-level proxy: truth fraction at QS*T where bracketed by anchors within 1 s
    tk = QS * T
    ok = np.zeros(6, bool); ft = np.zeros(6)
    for k in range(6):
        lo = np.searchsorted(tq, tk[k], side="right") - 1; hi = lo + 1
        if lo >= 0 and hi < len(tq) and tq[hi] - tq[lo] <= 1.0:
            ok[k] = True; ft[k] = fa[lo] + wrap(fa[hi] - fa[lo]) * (tk[k] - tq[lo]) / (tq[hi] - tq[lo])
        elif lo >= 0 and abs(tq[lo] - tk[k]) < 1e-9: ok[k] = True; ft[k] = fa[lo]
    for s in SUBS:
        pf = R[s]["PF"][i]; dk = wrap(ft - pf) * Lm
        P = R[s]["xy"][i].reshape(6, 2)
        sp = np.nan
        if ok.all():
            tr6 = P + at(t, pf + wrap(ft - pf)) - at(t, pf)
            plen = np.linalg.norm(np.diff(tr6, axis=0), axis=1).sum()
            sp = path_error(P, tr6, plen)
        knots.append(dict(sub=s, clip=c, track=t, nk=int(ok.sum()), rms=np.sqrt(np.mean(dk[ok]**2)) if ok.any() else np.nan,
                          mabs=np.mean(np.abs(dk[ok])) if ok.any() else np.nan, signed=np.mean(dk[ok]) if ok.any() else np.nan,
                          epath=sp, allsix=bool(ok.all()), blend=c in blend))
DF = pd.DataFrame(rows); KD = pd.DataFrame(knots)
DF.to_csv(W/"anchor_err_by_clip.csv", index=False); KD.to_csv(W/"anchor_knot_by_clip.csv", index=False)
clmap = lambda cl: np.array([cmap.get(c, "solo|" + c) for c in cl])
def anchor_table(sel, name):
    print(f"\n--- anchor error, anchors grouped by clip time (|err| m of implied track position at anchor; clip-mean then mean over clips); subset: {name}")
    out = []
    for r_ in ("start", "interior", "end", "all"):
        base = DF[(DF.region == r_) & sel(DF)]
        piv = base.pivot(index="clip", columns="sub", values="mabs").dropna()
        pm = base.pivot(index="clip", columns="sub", values="medabs").dropna().reindex(piv.index)
        sg = base.pivot(index="clip", columns="sub", values="signed").dropna().reindex(piv.index)
        if len(piv) < 5: continue
        trk_ = np.array([track[ix[c]] for c in piv.index])
        # anchor-pooled median / mean
        print(f" region {r_:9s} clips={len(piv):4d} anchors={int(base[base['sub']=='v4a'].n.sum())}")
        line = "   sub     mean|e|  median(clip med|e|)  mean signed"
        print(line)
        for s in SUBS:
            print(f"   {s}   {piv[s].mean():7.2f}  {pm[s].median():7.2f}  {sg[s].mean():+7.2f}")
        bs = boot(np.c_[[piv[b].values - piv[a].values for a, b in STEPS]].T, clmap(piv.index), trk_)
        for k, (a, b) in enumerate(STEPS):
            print(f"   d|e| {a}->{b}: pooled {fmt(bs['pool'][k], bs['pool_ci'][:, k])} m   track-wtd {fmt(bs['tw'][k], bs['tw_ci'][:, k])} m  (clusters {bs['nclu']})")
anchor_table(lambda x: ~x.blend | True, "ALL 578 anchored clips (v4m circular for the 514 blended)")
anchor_table(lambda x: ~x.blend, "64 NON-blended clips only (v4m == v4l there)")
anchor_table(lambda x: x.blend, "514 blended clips only (v4m circular)")
print("\n--- knot-level (six QS*T knots bracketed by anchors within 1 s): along-track error of the submission's path points (m)")
for name, sel in (("all", lambda x: x.clip == x.clip), ("non-blended", lambda x: ~x.blend), ("blended", lambda x: x.blend)):
    kk = KD[sel(KD) & KD.nk.gt(0)]
    p = kk.pivot(index="clip", columns="sub", values="rms").dropna()
    print(f" subset {name}: clips with >=1 bracketed knot: {len(p)}; all-six: {int(KD[sel(KD)&KD.allsix&(KD['sub']=='v4a')].shape[0])}")
    if len(p) < 5: continue
    print("   rms along-track knot error mean over clips (m): " + "  ".join(f"{s} {p[s].mean():.2f}" for s in SUBS))
    sg = kk.pivot(index="clip", columns="sub", values="signed").dropna()
    print("   signed (pred-truth sign: truth-pred) mean (m):  " + "  ".join(f"{s} {sg[s].mean():+.2f}" for s in SUBS))
    trk_ = np.array([track[ix[c]] for c in p.index])
    bs = boot(np.c_[[p[b].values - p[a].values for a, b in STEPS]].T, clmap(p.index), trk_)
    for k, (a, b) in enumerate(STEPS):
        print(f"   d rms {a}->{b}: {fmt(bs['pool'][k], bs['pool_ci'][:, k])} m")
    q = KD[sel(KD) & KD.allsix].pivot(index="clip", columns="sub", values="epath").dropna()
    if len(q) >= 3:
        print(f"   along-track-only e_path (metric path_error, lateral error excluded) on {len(q)} all-six clips: " + "  ".join(f"{s} {q[s].mean():.4f} (s_path {np.clip(1-q[s]/0.2,0,1).mean():.4f})" for s in SUBS))

# =========================== (b) pairs
print("\n================ (b) TEST-TEST EXACT-FOOTAGE PAIRS ================")
pairs["chain_key"] = [cmap.get(a) for a in pairs.clip_a]
assert pairs.chain_key.notna().all()
assert all(cmap.get(b) == k for b, k in zip(pairs.clip_b, pairs.chain_key))
pe_a, pe_b = pairs.clip_a.isin(E).to_numpy(), pairs.clip_b.isin(E).to_numpy()
chainE = np.array([chain_has_E[tuple([k.split("|")[0], int(k.split("|")[1])])] for k in pairs.chain_key])
chainA = np.array([chain_has_A[tuple([k.split("|")[0], int(k.split("|")[1])])] for k in pairs.chain_key])
cls = np.where(pe_a | pe_b, np.where(pe_a & pe_b, "E-E", "one-exact"), np.where(chainE, "chain-touches-exact(no exact member in pair)",
      np.where(chainA, "chain-has-anchor-clip", "test-only")))
pairs["cls"] = cls
print(pairs.cls.value_counts().to_string())
pr = []
for k, r_ in enumerate(pairs.itertuples()):
    ia, ib = ix[r_.clip_a], ix[r_.clip_b]; na, nb = N[r_.clip_a], N[r_.clip_b]; off = r_.offset
    lo, hi = max(0, -off), min(na, nb - off)
    if hi - lo < 20: continue
    fr = np.arange(lo, hi, 10) + 0.5
    ta, tb = fr / 50.0, (fr + off) / 50.0
    t = track[ia]
    row = dict(pair=k, track=t, cl=r_.chain_key, cls=r_.cls, ov_s=(hi - lo) / 50.0)
    for s in SUBS:
        dd = wrap(curve(s, ia, ta) - curve(s, ib, tb)) * L[t]
        row[f"med_{s}"] = np.median(np.abs(dd)); row[f"mean_{s}"] = np.abs(dd).mean(); row[f"sg_{s}"] = dd.mean()
    pr.append(row)
PD = pd.DataFrame(pr); PD.to_csv(W/"pair_inconsistency.csv", index=False)
print("pairs used:", len(PD), " overlap median s:", PD.ov_s.median())
def pair_table(mask, name):
    P = PD[mask]
    if len(P) < 10: print(f"\n--- {name}: {len(P)} pairs, skipped"); return
    print(f"\n--- {name}: pairs={len(P)}, chains={P.cl.nunique()}, tracks={P.track.nunique()}")
    print("   sub   mean|d|  median-of-pair-median|d|  p90  mean signed|offset|")
    for s in SUBS:
        print(f"   {s}  {P[f'mean_{s}'].mean():6.2f}  {P[f'med_{s}'].median():6.2f}  {np.percentile(P[f'med_{s}'],90):6.2f}  {np.abs(P[f'sg_{s}']).mean():6.2f}")
    V = np.c_[[P[f"mean_{b}"].values - P[f"mean_{a}"].values for a, b in STEPS]].T
    bs = boot(V, P.cl.values, P.track.values)
    for k, (a, b) in enumerate(STEPS):
        print(f"   d mean|d| {a}->{b}: pooled {fmt(bs['pool'][k], bs['pool_ci'][:, k])} m   track-wtd {fmt(bs['tw'][k], bs['tw_ci'][:, k])} m")
for name, m in (("ALL pairs", PD.cls == PD.cls), ("test-only chains (no exact member, no anchor clip)", PD.cls == "test-only"),
                ("chains containing an anchor (partial-overlap) clip, no exact", PD.cls == "chain-has-anchor-clip"),
                ("pairs touching train via exact link (chain has exact clip; no exact in pair)", PD.cls.str.startswith("chain-touches")),
                ("one member exact (other referenced to truth if copied label)", PD.cls == "one-exact"),
                ("both exact", PD.cls == "E-E"),
                ("train-touching (any of exact classes + anchor)", PD.cls != "test-only")):
    pair_table(m, name)
# tracks table for test-only pairs: v4a vs v4h vs v4l
print("\n--- per-track test-only mean|d| (m): v4a v4e v4h v4l")
P = PD[PD.cls == "test-only"]
print(P.groupby("track")[["mean_v4a","mean_v4e","mean_v4h","mean_v4l"]].agg("mean").assign(n=P.groupby("track").size()).round(2).to_string())

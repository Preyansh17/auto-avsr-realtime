import sys, json
import numpy as np, pandas as pd
sys.path.insert(0, "/scratch/pa2753/f1/work/proxy")
import shift_proxy as sp
R = "/scratch/pa2753/f1"; E = f"{R}/work/proxy/eval"; AE = f"{R}/work/addons/eval"
ctx = sp.Ctx(R)
print("test classes", ctx.summary(), "pass-through", ctx.f, "anchor gain (val, per clip)", ctx.anchor_gain_val, flush=True)
def f(arm, S):
    if arm == "v5m": return f"{AE}/perclip_base_{S}.csv"
    return f"{E}/perclip_{arm}_{S}.csv"
CASES = [  # name, base, cand, LB, anchored mode, type, anchor stage gain
    ("path_audio v4a->v4e", "a1", "v4e", 0.0016, "pass", "audio", 0),
    ("stacker v4e->v4h", "v4e", "v4h", 0.0037, "pass", "audio", 0),
    ("RATE+seam+anchors v4h->v4r", "v4h", "v4r", 0.0009, "pass", "audio", 1),
    ("A1 swap v4m->v5m", "v4r", "v5m", 0.0036, "pass", "visual", 0),
    ("cand_A (A1 path pts)", "v4r", "candA", -0.0032, "pass", "audio", 0),
    ("cand_B (stack revert aff1<.75)", "v4r", "candB", -0.0003, "zero", "audio", 0),
    ("v4b (span blend audio)", "a1", "v4b", -0.0023, "pass", "audio", 0),
]
anch_mass = ctx.test[ctx.test.track.isin(ctx.tracks)].assign(a=lambda x: x.kind == "anchored").groupby("track").a.mean().mean()
rows = []; full = {}
for S in ("ho", "oof"):
    for nm, b, c, lb, am, ty, ag in CASES:
        base = sp._read(f(b, S)); cand = sp._read(f(c, S))
        d = sp.paired(base, cand, ctx, S)
        gain = ctx.anchor_gain_val if ag else 0.0
        r = sp.proxy(d, ctx, 10, am, gain, 1000)
        plain = r["plain_est_lb"] + (anch_mass * gain * sp.SEEN_LB_FACTOR if ag else 0.0)
        rows.append(dict(case=nm, set=S, lb=lb, type=ty, plain=plain, plain_noanchor=r["plain_est_lb"], proxy=r["est_lb"], ci_lo=r["ci95"][0], ci_hi=r["ci95"][1],
                         plain_lo=r["plain_ci95"][0], plain_hi=r["plain_ci95"][1], cov_cell=r["coverage"]["testonly_mass_sparse_cell"], cov_band=r["coverage"]["testonly_mass_sparse_band"], n=r["n_clips"]))
        full[f"{nm}|{S}"] = r
        print(S, nm, "plain %+.5f proxy %+.5f [%+.5f, %+.5f] cov_cell %.3f" % (plain, r["est_lb"], *r["ci95"], r["coverage"]["testonly_mass_sparse_cell"]), flush=True)
df = pd.DataFrame(rows); df.to_csv(f"{R}/work/proxy/backtest_rows.csv", index=False)
json.dump(full, open(f"{R}/work/proxy/backtest_full.json", "w"), default=float)
# ---- apply to the v5n arms (v5m base is the baseline)
ap = []
for arm in ("span2", "sift", "shape_w1.0", "span2_sift", "span2_sift_shape_w1.0"):
    for S in ("ho", "oof"):
        try:
            base = sp._read(f("v5m", S)); cand = sp._read(f"{AE}/perclip_{arm}_{S}.csv")
        except FileNotFoundError:
            continue
        d = sp.paired(base, cand, ctx, S); r = sp.proxy(d, ctx, 10, "pass", 0.0, 1000)
        ap.append(dict(arm=arm, set=S, plain=r["plain_est_lb"], proxy=r["est_lb"], lo=r["ci95"][0], hi=r["ci95"][1], cov=r["coverage"]["testonly_mass_sparse_cell"]))
pd.DataFrame(ap).to_csv(f"{R}/work/proxy/backtest_v5n_arms.csv", index=False)
print(pd.DataFrame(ap).round(5).to_string())
# ---- statistics
def rk(x): return pd.Series(x).rank().to_numpy()
def spear(a, b): return float(np.corrcoef(rk(a), rk(b))[0, 1])
W = df.pivot(index="case", columns="set")
order = [c[0] for c in CASES]
lb = np.array([c[3] for c in CASES]); ty = np.array([c[5] for c in CASES])
est = {"plain_ho": df[df.set == "ho"].set_index("case").loc[order].plain.to_numpy(), "plain_oof": df[df.set == "oof"].set_index("case").loc[order].plain.to_numpy(),
       "proxy_ho": df[df.set == "ho"].set_index("case").loc[order].proxy.to_numpy(), "proxy_oof": df[df.set == "oof"].set_index("case").loc[order].proxy.to_numpy()}
big = np.abs(lb) >= 0.001
def loo_scale(e, lb, groups=None):
    out = np.zeros(len(e))
    for i in range(len(e)):
        m = np.arange(len(e)) != i
        if groups is not None:
            m2 = m & (groups == groups[i])
            if m2.sum() == 0: m2 = m & (groups != groups[i]) if False else m  # fallback: pooled others (reported)
            m = m2
        k = (e[m] * lb[m]).sum() / (e[m] ** 2).sum()
        out[i] = k * e[i]
    return out
summ = []
for k, e in est.items():
    err = np.abs(e - lb)
    row = dict(est=k, spearman=spear(e, lb), mean_abs_err=err.mean(), mean_ratio_big=np.mean(e[big] / lb[big]), median_ratio_big=np.median(e[big] / lb[big]), sum_ratio=e.sum() / lb.sum(),
               sign_neg_ok=bool(np.all(e[lb < 0] < 0)), order_ok=bool(e[0] < e[1]))
    l1 = loo_scale(e, lb); row["loo_global_scale_err"] = np.abs(l1 - lb).mean()
    # per type constants LOO (visual left out -> no visual case remains -> fallback factor 1.0; also pooled-others variant)
    l2 = np.zeros(len(e)); l3 = np.zeros(len(e))
    for i in range(len(e)):
        m = (np.arange(len(e)) != i) & (ty == ty[i])
        kk = (e[m] * lb[m]).sum() / (e[m] ** 2).sum() if m.sum() else 1.0
        l2[i] = kk * e[i]
        mo = np.arange(len(e)) != i
        kk3 = (e[m] * lb[m]).sum() / (e[m] ** 2).sum() if m.sum() else (e[mo] * lb[mo]).sum() / (e[mo] ** 2).sum()
        l3[i] = kk3 * e[i]
    row["loo_type_const_err_fallback1"] = np.abs(l2 - lb).mean(); row["loo_type_const_err_fallback_pooled"] = np.abs(l3 - lb).mean()
    row["loo_type_const_sign_neg_ok"] = bool(np.all(l3[lb < 0] < 0)); row["loo_type_const_order_ok"] = bool(l3[0] < l3[1])
    summ.append(row)
S_ = pd.DataFrame(summ); S_.to_csv(f"{R}/work/proxy/backtest_stats.csv", index=False)
pd.set_option("display.width", 250)
t = pd.DataFrame({"case": order, "LB": lb, **{k: v for k, v in est.items()}})
print(t.round(5).to_string()); print(S_.round(5).to_string())

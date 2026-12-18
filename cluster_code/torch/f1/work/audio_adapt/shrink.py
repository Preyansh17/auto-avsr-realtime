import sys, numpy as np, pandas as pd
sys.path.insert(0, "repo/src")
from speed_from_map import resample
from pathlib import Path
D = Path("data")
tr = pd.read_csv(D/"train.csv").set_index("clip_id")
L = {t: resample(D, t)[1] for t in tr.track.unique()}
z = np.load("preds/audio_speed/test_speed.npz")
dist = {c: float(z["speed"][z["offsets"][i]:z["offsets"][i+1]].astype(np.float64).sum()*0.02) for i, c in enumerate(z["clip_ids"])}
ex = pd.read_csv("preds/end_stack/overlap_detect.csv").set_index("clip_id")
ch = pd.read_csv("preds/test_chains/chains_test.csv").set_index("clip_id")
s = pd.read_csv("preds/sub/sub_v4h_endstack3.csv").set_index("clip_id")
def mk(df, T):
    r = df[["track","fraction_start","fraction_end"]].copy()
    r["span"] = [((b-a)%1)*L[t] for a,b,t in zip(r.fraction_start, r.fraction_end, r.track)]
    r["aud"] = 0.995*r.index.map(dist); r["dur"] = T.reindex(r.index)
    return r.dropna()
T = tr.duration_s
te = pd.read_csv(D/"test.csv").set_index("clip_id") if (D/"test.csv").exists() else None
nT = {c: (z["offsets"][i+1]-z["offsets"][i])*0.02 for i, c in enumerate(z["clip_ids"])}
Tall = pd.Series(nT)
t = mk(s.loc[ex.index], Tall)
t["exact"] = (ex.score >= 0.995); t["chain"] = ch.chain.reindex(t.index)
t["touch"] = t.groupby("chain").exact.transform("max").fillna(t.exact).astype(bool)
ho = pd.read_parquet("bundle/v3_bundle/a1_v3_refine2/holdout.parquet")
h = tr.loc[ho.index.intersection(list(dist))]
h = mk(h, Tall)
for name, g in [("holdout(true span)", h), ("test touch-train", t[t.touch]), ("test-only", t[~t.touch])]:
    vs, va = g.span/g.dur, g.aud/g.dur
    # regress audio mean speed on reference mean speed: slope < 1 = shrinkage
    b = np.polyfit(vs, va, 1)
    tm = g.groupby("track").apply(lambda x: pd.Series({"vs": (x.span/x.dur).median(), "ra": (x.aud/x.span).median()}))
    bt = np.polyfit(tm.vs, tm.ra, 1)
    print(f"{name:20s} n={len(g)} mean v_ref {vs.mean():.1f} v_aud {va.mean():.1f}; aud = {b[0]:.3f}*ref + {b[1]:.2f}; per-track ratio vs speed slope {bt[0]*10:.4f}/10mps")
# leave-one-track-out affine correction on test-only clips; per-frame v_corr = (v - b)/a, distance = sum v_corr dt
o = t[~t.touch].copy()
sp = {c: z["speed"][z["offsets"][i]:z["offsets"][i+1]].astype(np.float64) for i, c in enumerate(z["clip_ids"])}
res = []
for tk, g in o.groupby("track"):
    f = o[o.track != tk]
    a, b = np.polyfit(f.span/f.dur, f.aud/f.dur, 1)
    sc = 0.995 / np.median(f.aud/f.span)
    for c, r in g.iterrows():
        v = sp[c]
        res.append(dict(track=tk, span=r.span, aud=r.aud, glob=r.aud*sc/0.995, aff=0.995*np.clip((v-b)/a, 0, None).sum()*0.02))
res = pd.DataFrame(res)
for k in ("aud", "glob", "aff"):
    e = res[k] - res.span
    print(f"{k:5s} |err| med {e.abs().median():.1f}  bias med {e.median():+.1f}  p90 {e.abs().quantile(.9):.1f}")
print(res.assign(e0=(res.aud-res.span).abs(), e1=(res.aff-res.span).abs()).groupby("track")[["e0","e1"]].median().round(1).T.to_string())
a, b = np.polyfit(o.span/o.dur, o.aud/o.dur, 1); print("ALL-track fit a=%.4f b=%.3f" % (a, b))
print("=== clip-level inverse affine (b) vs global (a), LOTO on test-only seen ===")
res = []
for tk, g in o.groupby("track"):
    f = o[o.track != tk]
    a, b = np.polyfit(f.span/f.dur, f.aud/f.dur, 1)
    sc = 1 / np.median(f.aud/f.span)
    m = g.aud/g.dur
    res.append(pd.DataFrame({"track": tk, "span": g.span, "vref": g.span/g.dur, "vaud": m, "raw": g.aud, "a": g.aud*sc, "b": g.aud*((m-b)/a)/m}))
res = pd.concat(res)
for k in ("raw", "a", "b"):
    e = res[k] - res.span
    print(f"{k:4s} |err| med {e.abs().median():.1f}  bias med {e.median():+.1f}  p90 {e.abs().quantile(.9):.1f}  rel|err| med {(e/res.span).abs().median()*100:.2f}%")
tm = res.groupby("track").vaud.transform("median")
res["bin"] = pd.cut(tm, [0, 40, 50, 55, 60, 100])
res["clipbin"] = pd.cut(res.vaud, [0, 40, 50, 55, 60, 100])
for col in ("bin", "clipbin"):
    print("by", "track-mean audio speed" if col == "bin" else "clip audio speed", "(m/s): |err| med / bias med")
    out = res.groupby(col, observed=True).apply(lambda x: pd.Series({"n": len(x), **{f"{k}_abs": (x[k]-x.span).abs().median() for k in ("raw","a","b")}, **{f"{k}_bias": (x[k]-x.span).median() for k in ("raw","a","b")}}))
    print(out.round(1).to_string())
print(res.groupby("track").agg(v=("vaud","median"), n=("span","size"), raw=("raw", lambda s: 0), ).drop(columns="raw").join(res.assign(ea=(res.a-res.span).abs(), eb=(res.b-res.span).abs(), ba=res.a-res.span, bb=res.b-res.span).groupby("track")[["ea","eb","ba","bb"]].median()).round(1).sort_values("v").to_string())

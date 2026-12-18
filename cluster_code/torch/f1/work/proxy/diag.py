import sys
import numpy as np, pandas as pd
sys.path.insert(0, "/scratch/pa2753/f1/work/proxy")
import shift_proxy as sp
R = "/scratch/pa2753/f1"; E = f"{R}/work/proxy/eval"; AE = f"{R}/work/addons/eval"
ctx = sp.Ctx(R)
pd.set_option("display.width", 250)
t = ctx.test[ctx.test.kind == "testonly"]
lab = [f"{sp.EDGES[i]}-{sp.EDGES[i+1]}" for i in range(sp.NB)]
tb = t.band.value_counts().reindex(range(sp.NB)).fillna(0)
out = pd.DataFrame({"band": lab, "testonly_n": tb.to_numpy(), "testonly_share": (tb / tb.sum()).to_numpy()})
for S in ("ho", "oof"):
    a = ctx.aff.xs(S, level="role"); b = pd.cut(a, sp.EDGES, labels=False)
    out[f"{S}_n"] = b.value_counts().reindex(range(sp.NB)).fillna(0).to_numpy()
    out[f"{S}_share"] = out[f"{S}_n"] / out[f"{S}_n"].sum()
print(out.round(3).to_string())
print("test-only share below 0.7: %.3f; ho share below 0.7: %.4f (n=%d); oof %.4f (n=%d)" % (out.testonly_share[:2].sum(), out.ho_share[:2].sum(), out.ho_n[:2].sum(), out.oof_share[:2].sum(), out.oof_n[:2].sum()))
print("test-only share below 0.75: %.3f; ho n=%d; oof n=%d" % (out.testonly_share[:3].sum(), out.ho_n[:3].sum(), out.oof_n[:3].sum()))
# per-case clip-weighted band means of the paired delta
def f(arm, S): return f"{AE}/perclip_base_{S}.csv" if arm == "v5m" else f"{E}/perclip_{arm}_{S}.csv"
CASES = [("v4e", "a1", "v4e"), ("v4h", "v4e", "v4h"), ("rate", "v4h", "v4r"), ("a1swap", "v4r", "v5m"), ("candA", "v4r", "candA"), ("candB", "v4r", "candB"), ("v4b", "a1", "v4b")]
for S in ("ho", "oof"):
    rows = {}
    for nm, b, c in CASES:
        d = sp.paired(sp._read(f(b, S)), sp._read(f(c, S)), ctx, S)
        g = d.groupby("band").score.mean().reindex(range(sp.NB))
        rows[nm] = g.to_numpy()
    r = pd.DataFrame(rows, index=lab); print(S, "mean paired delta by aff1 band (clip-weighted)"); print((r * 1000).round(2).to_string(), "(x1e-3)")
# K sensitivity
print("K sensitivity (proxy est-LB x1e4)")
anch_mass = ctx.test[ctx.test.track.isin(ctx.tracks)].assign(a=lambda x: x.kind == "anchored").groupby("track").a.mean().mean()
for S in ("ho", "oof"):
    for K in (3, 10, 30, 100, 1e6):
        line = []
        for nm, b, c in CASES:
            d = sp.paired(sp._read(f(b, S)), sp._read(f(c, S)), ctx, S)
            am = "zero" if nm == "candB" else "pass"
            r = sp.proxy(d, ctx, K, am, ctx.anchor_gain_val if nm == "rate" else 0.0, 0)
            line.append("%s %+.1f" % (nm, 1e4 * r["est_lb"]))
        print(S, "K=%g" % K, " | ".join(line))

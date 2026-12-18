"""Independent re-implementation of the shift proxy (does not import work/proxy/shift_proxy.py)."""
import glob, sys, json
import numpy as np, pandas as pd
R = "/scratch/pa2753/f1"; E = f"{R}/work/proxy/eval"; AE = f"{R}/work/addons/eval"
EDGES = np.array([0, .6, .7, .75, .8, .85, .9, .95, 1.01]); NB = 8; F20 = 20 / 23
pd.set_option("display.width", 250)

# ---- aff1, own code, check duplicates
frames = []
for d in ("align_seg2full", "align_seg1full", "align_seg4full"):
    x = pd.concat([pd.read_csv(f, usecols=["clip_id", "role", "aff1"]) for f in glob.glob(f"{R}/preds/{d}/align_*.csv")])
    dup = x[x.duplicated(["clip_id", "role"], keep=False)]
    mx = dup.groupby(["clip_id", "role"]).aff1.agg(lambda s: s.max() - s.min()).max() if len(dup) else 0
    print(d, "rows", len(x), "dup keys", len(dup), "max dup diff", mx)
    frames.append(x.groupby(["role", "clip_id"]).aff1.mean().rename(d))
aff = pd.concat(frames, axis=1)
print("clips missing one of 3 runs:", int(aff.isna().any(axis=1).sum()), "of", len(aff))
aff = aff.mean(axis=1)
print(aff.groupby(level=0).size())

tr = pd.read_csv(f"{R}/data/train.csv"); seen = sorted(set(tr.track)); print("seen tracks", len(seen))
ov = pd.read_csv(f"{R}/preds/end_stack/overlap_detect.csv")
ch = pd.read_csv(f"{R}/preds/test_chains/chains_test.csv")
anc = set(pd.read_csv(f"{R}/repo_b/output/a1_mlpe/v5m_anchor_rows_v5l.csv").clip_id)
T = ov[ov.track.isin(seen)].copy()
print("test seen clips", len(T), "all ov clips", len(ov), "chains clips", len(ch), "in ov", ch.clip_id.isin(ov.clip_id).mean())
T["exact"] = T.score >= 0.995; T["anch"] = T.clip_id.isin(anc) & ~T.exact
bad = set()
for _, g in ch.groupby("chain"):
    if (g.clip_id.isin(T.clip_id[T.exact | T.anch])).any(): bad |= set(g.clip_id)
T["touch"] = T.clip_id.isin(bad) & ~T.exact & ~T.anch
T["to"] = ~(T.exact | T.anch | T.touch)
print("exact", T.exact.sum(), "anch", T.anch.sum(), "touch", T.touch.sum(), "testonly", T.to.sum())
T["aff"] = aff.xs("test", level="role").reindex(T.clip_id).to_numpy()
T["band"] = np.where(T.aff.isna(), -1, np.digitize(T.aff.fillna(0), EDGES[1:-1]))
print("test missing aff1", int(T.aff.isna().sum()))
fo = pd.read_csv(f"{R}/splits/folds.csv").set_index("clip_id"); lap = (fo.track + ":" + fo.lap_id.astype(str))

# anchor slopes own code
a = pd.read_csv(f"{R}/preds/anchor/anchor_eval_val.csv")
b = a[a["var"] == "base"].set_index("clip_id"); c = a[a["var"] == "anchor"].set_index("clip_id").loc[b.index]
ss = lambda x: np.clip(1 - x.e_start / 100, 0, 1); sg = lambda x: np.clip(1 - x.e_span / 60, 0, 1)
fst = np.polyfit(ss(b), ss(c), 1)[0]; fsp = np.polyfit(sg(b), sg(c), 1)[0]
print("anchor slopes start %.3f span %.3f" % (fst, fsp), "anchor gain/clip", (c.score - b.score).mean())
AGAIN = float((c.score - b.score).mean())

def load(p):
    d = pd.read_csv(p).drop_duplicates("clip_id").set_index("clip_id"); return d
def f(arm, S): return f"{AE}/perclip_base_{S}.csv" if arm == "v5m" else f"{E}/perclip_{arm}_{S}.csv"

def delta(base, cand, S):
    ids = base.index.intersection(cand.index)
    d = pd.DataFrame({q: cand.loc[ids, q] - base.loc[ids, q] for q in ("score", "s_start", "s_span", "s_path")})
    d["track"] = base.loc[ids, "track"]; d = d[d.track.isin(seen)]
    d["aff"] = aff.xs(S, level="role").reindex(d.index).to_numpy()
    d["band"] = np.where(d.aff.isna(), -1, np.digitize(d.aff.fillna(0), EDGES[1:-1]))
    return d

def plain(d, extra=0.0): return d.groupby("track").score.mean().mean() * F20

def proxy(d, mode, anchored="pass", gain=0.0):
    """mode: 'K10' two-level shrink; 'bandonly' cross-track band means; 'cellraw' circuit-band raw if n>=5 else band mean; 'massonly' plain circuit mean x non-exact mass"""
    gm = d.score.mean()
    bm = d.groupby("band").score.agg(["sum", "count"]).reindex(range(-1, NB)).fillna(0)
    tot = []
    for t in seen:
        dt = d[d.track == t]; Tt = T[T.track == t]; n = len(Tt)
        cell = dt.groupby("band").score.agg(["sum", "count"]).reindex(range(-1, NB)).fillna(0)
        def mu(bd, q="score"):
            if mode == "massonly": return dt[q].mean() if len(dt) else 0.0
            cs = dt[dt.band == bd][q].sum(); cn = (dt.band == bd).sum()
            bsum = d[d.band == bd][q].sum(); bn = (d.band == bd).sum()
            bmean = (bsum + 10 * d[q].mean()) / (bn + 10)
            if mode == "bandonly": return bmean
            if mode == "cellraw": return cs / cn if cn >= 5 else bmean
            return (cs + 10 * bmean) / (cn + 10)
        val = 0.0
        for bd in range(-1, NB):
            w_to = ((Tt.to | Tt.touch) & (Tt.band == bd)).sum() / n
            val += w_to * mu(bd)
            w_a = (Tt.anch & (Tt.band == bd)).sum() / n
            if anchored == "pass" and w_a:
                val += w_a * (0.25 * fst * mu(bd, "s_start") + 0.15 * fsp * mu(bd, "s_span") + 0.5 * mu(bd, "s_path") + gain)
        tot.append(val)
    return np.mean(tot) * F20

CASES = [("path_audio", "a1", "v4e", .0016, "pass", 0), ("stacker", "v4e", "v4h", .0037, "pass", 0), ("rate", "v4h", "v4r", .0009, "pass", 1),
         ("a1swap", "v4r", "v5m", .0036, "pass", 0), ("candA", "v4r", "candA", -.0032, "pass", 0), ("candB", "v4r", "candB", -.0003, "zero", 0), ("v4b", "a1", "v4b", -.0023, "pass", 0)]
anch_mass = np.mean([T[T.track == t].anch.mean() for t in seen])
rows = []
for S in ("ho", "oof"):
    for nm, bb, cc, lb, am, ag in CASES:
        d = delta(load(f(bb, S)), load(f(cc, S)), S)
        g = AGAIN if ag else 0.0
        r = dict(set=S, case=nm, lb=lb, n=len(d), plain=plain(d) + anch_mass * g * F20)
        for mode in ("K10", "bandonly", "cellraw", "massonly"):
            r[mode] = proxy(d, mode, am, g)
        rows.append(r)
df = pd.DataFrame(rows); print((df.set_index(["set", "case"]) * 1).round(5).to_string())
df.to_csv(f"{R}/work/proxy_verify/verify_rows.csv", index=False)
for S in ("ho", "oof"):
    x = df[df.set == S]; lb = x.lb.to_numpy(); big = np.abs(lb) >= .001
    for k in ("plain", "K10", "bandonly", "cellraw", "massonly"):
        e = x[k].to_numpy()
        kk = (e * lb).sum() / (e ** 2).sum()
        loo = np.array([(e[np.arange(7) != i] * lb[np.arange(7) != i]).sum() / (e[np.arange(7) != i] ** 2).sum() * e[i] for i in range(7)])
        print(S, k, "MAE %.5f" % np.abs(e - lb).mean(), "ratio %.2f" % np.mean(e[big] / lb[big]), "negok", bool(np.all(e[lb < 0] < 0)),
              "order", bool(e[0] < e[1]), "LOOscale MAE %.5f" % np.abs(loo - lb).mean(), "k=%.3f" % kk)

# ---- v5n arms
base = {S: load(f("v5m", S)) for S in ("ho", "oof")}
out = []
for arm in ("span2", "sift", "shape_w1.0", "span2_sift", "span2_sift_shape_w1.0"):
    r = dict(arm=arm)
    for S in ("ho", "oof"):
        try: cd = load(f"{AE}/perclip_{arm}_{S}.csv")
        except FileNotFoundError: continue
        d = delta(base[S], cd, S)
        r[f"plain_{S}"] = plain(d); r[f"K10_{S}"] = proxy(d, "K10"); r[f"band_{S}"] = proxy(d, "bandonly")
    out.append(r)
print(pd.DataFrame(out).round(5).to_string())
pd.DataFrame(out).to_csv(f"{R}/work/proxy_verify/verify_v5n.csv", index=False)

# ---- band table for 3 key cases
for S in ("ho", "oof"):
    print(S, "band delta x1e3 (n)")
    for nm, bb, cc, *_ in CASES:
        if nm not in ("a1swap", "candA", "v4b"): continue
        d = delta(load(f(bb, S)), load(f(cc, S)), S); g = d.groupby("band").score.agg(["mean", "count"])
        print(nm, [(int(i), round(1e3 * m, 1), int(n)) for i, (m, n) in g.iterrows()])
tb = T[T.to].band.value_counts(normalize=True).sort_index(); print("testonly shares", tb.round(3).to_dict())

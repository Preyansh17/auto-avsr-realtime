import sys; sys.path.insert(0, "/scratch/pa2753/f1/work/lb_attr/stress")
from common import *
import json
W_ = R / "work/lb_attr/stress"; OUTD = R / "work/lb_attr/syn"
tr, fo, h, L, tp, vm = setup()
ids = list(h.index); hh = h.loc[ids]; truth = tr.loc[ids]; tps = {c: tp[c] for c in ids}
lap = lap_key(fo, ids)
def sc(rows):
    s, o = score(rows[BASE], truth, L, tps); return s, o
sA, oA = sc(hh)
def rd(p): return pd.read_csv(p).set_index("clip_id").loc[ids]
E = R / "preds/end_stack"
rows = {"pa0": rd(E / "ho_rows_v4e.csv"), "sh_clean": rd(W_ / "stack_h/stack_clean.csv"), "sl_clean": rd(W_ / "stack_l/stack_clean.csv"),
        "sl_shm": rd(W_ / "stack_l/stack_shm.csv"), "sl_shh": rd(W_ / "stack_l/stack_shh.csv"), "sh_shm": rd(W_ / "stack_h/stack_shm.csv")}
objs = {k: sc(v) for k, v in rows.items()}
res = {"A1": sA}
print("A1", round(sA, 4))
for k, (s, o) in objs.items():
    print(k, round(s, 4), "delta", round(s - sA, 4)); res[k] = s
# ---- A. noise of a subset LB for a seen delta (clip-level resampling within track)
rng = np.random.default_rng(1)
trk = oA.track.to_numpy()
for k in ("pa0", "sh_clean", "sl_clean"):
    d = objs[k][1].score.to_numpy() - oA.score.to_numpy()
    print(f"{k}: per-clip delta mean {d.mean():+.4f} sd {d.std():.4f}  frac improved {np.mean(d>0):.2f}")
    for n_pub in (2000, 3500, 7108):
        m = n_pub // 20
        vals = []
        for _ in range(400):
            t = []
            for tk in np.unique(trk):
                dd = d[trk == tk]; t.append(rng.choice(dd, m).mean())
            vals.append(np.mean(t) * 20 / 23)
        print(f"   n_seen_pub={n_pub}: sd of est-LB delta {np.std(vals):.4f}")
        res[f"noise_{k}_{n_pub}"] = float(np.std(vals))
# ---- B. exact-footage dilution
ov = pd.read_csv(R / "preds/end_stack/overlap_detect.csv"); ov["exact"] = ov.score >= 0.995
share = ov.groupby("track").exact.mean()
dtrk = pd.Series(objs["sl_clean"][1].score.to_numpy() - oA.score.to_numpy()).groupby(trk).mean()
dil = ((1 - share.reindex(dtrk.index).fillna(0)) * dtrk).sum() / dtrk.sum()
print("exact share overall", ov.exact.mean().round(4), "track-mean", share.mean().round(4), "gain-weighted keep factor", round(dil, 4))
res["exact_keep_factor"] = float(dil)
# ---- C. blends of A1 with stack_l (clean / shm), components
def unwrap(a, ref): return ref + ((a - ref + 0.5) % 1 - 0.5)
def blend(new, alpha, parts=("ends", "path")):
    r = hh[BASE].copy()
    fs0, fe0 = hh.fraction_start.to_numpy(), hh.fraction_end.to_numpy()
    fs1 = unwrap(new.fraction_start.to_numpy(), fs0); fe1 = unwrap(new.fraction_end.to_numpy(), fe0)
    if "ends" in parts:
        r["fraction_start"] = (fs0 + alpha * (fs1 - fs0)) % 1; r["fraction_end"] = (fe0 + alpha * (fe1 - fe0)) % 1
    if "path" in parts:
        r[COLS] = hh[COLS].to_numpy() + alpha * (new[COLS].to_numpy() - hh[COLS].to_numpy())
    return r
print("blend table (delta vs A1 seen, est-LB x20/23)")
for nm in ("sl_clean", "sl_shh", "sl_shm"):
    for parts in (("ends", "path"), ("ends",), ("path",)):
        line = []
        for a in (0.25, 0.5, 0.7, 0.85, 1.0):
            s, _ = sc(blend(rows[nm], a, parts)); line.append(f"{a}:{(s - sA):+.4f}")
            res[f"blend_{nm}_{'+'.join(parts)}_{a}"] = s - sA
        print(nm, "+".join(parts), " ".join(line), flush=True)
json.dump(res, open(OUTD / "syn1.json", "w"), indent=1, default=float)
# ---- D. step size on test vs holdout
def stepstats(old, new, Lm):
    fs0, fe0 = old.fraction_start.to_numpy(), old.fraction_end.to_numpy()
    dfs = ((new.fraction_start.to_numpy() - fs0 + 0.5) % 1 - 0.5) * Lm
    dfe = ((new.fraction_end.to_numpy() - fe0 + 0.5) % 1 - 0.5) * Lm
    dp = np.sqrt(((new[COLS].to_numpy() - old[COLS].to_numpy()).reshape(-1, 6, 2) ** 2).sum(2)).mean(1)
    return dfs, dfe - dfs, dp
Lh = hh.track.map(L).to_numpy()
a, b, c = stepstats(hh, rows["sl_clean"], Lh)
print("HOLDOUT A1->v4l-stack  |dstart| med/mean %.2f/%.2f  |dspan| %.2f/%.2f  path move %.2f/%.2f  signed dspan mean %+.2f" % (np.median(abs(a)), abs(a).mean(), np.median(abs(b)), abs(b).mean(), np.median(c), c.mean(), b.mean()))
a, b, c = stepstats(hh, rows["pa0"], Lh)
print("HOLDOUT A1->v4e        |dstart| med/mean %.2f/%.2f  |dspan| %.2f/%.2f  path move %.2f/%.2f  signed dspan mean %+.2f" % (np.median(abs(a)), abs(a).mean(), np.median(abs(b)), abs(b).mean(), np.median(c), c.mean(), b.mean()))
S = R / "preds/sub"
v4a = pd.read_csv(S / "sub_v4a_drive.csv").set_index("clip_id")
v4m = pd.read_csv(S / "sub_v4m_seen_v4a_unseen.csv").set_index("clip_id")
v4h = pd.read_csv(S / "sub_v4h_seen_v4a_unseen.csv").set_index("clip_id")
v4e = pd.read_csv(S / "sub_v4e_seen_v4a_unseen.csv").set_index("clip_id")
ch = pd.read_csv(R / "preds/test_chains/chains_test.csv")
an = set(pd.read_csv(R / "work/anchor_v4l/anchor_info_test.csv").clip_id)
ex = set(ov[ov.exact].clip_id)
bad = set()
for c_, g in ch.groupby("chain"):
    if set(g.clip_id) & (ex | an): bad |= set(g.clip_id)
seen = [c for c in v4a.index if v4a.at[c, "track"] not in UNSEEN]
cls = pd.Series({c: ("exact" if c in ex else ("touch" if c in bad else "testonly")) for c in seen})
print(cls.value_counts().to_dict())
Lt = v4a.loc[seen, "track"].map(L).to_numpy()
for nm, new in (("v4e", v4e), ("v4h", v4h), ("v4m", v4m)):
    a, b, c = stepstats(v4a.loc[seen], new.loc[seen], Lt)
    for k in ("exact", "touch", "testonly"):
        m = (cls.reindex(seen).to_numpy() == k)
        print(f"TEST v4a->{nm} {k:8s} n={m.sum():5d} |dstart| med/mean {np.median(abs(a[m])):.2f}/{abs(a[m]).mean():.2f}  |dspan| {np.median(abs(b[m])):.2f}/{abs(b[m]).mean():.2f}  path move {np.median(c[m]):.2f}/{c[m].mean():.2f}  signed dspan mean {b[m].mean():+.2f}")
# per-track signed span change test-only vs holdout (A1->stack_l)
a, b, c = stepstats(v4a.loc[seen], v4m.loc[seen], Lt)
m = cls.reindex(seen).to_numpy() == "testonly"
tt = pd.DataFrame(dict(track=v4a.loc[seen, "track"].to_numpy()[m], dspan=b[m], dstart=a[m]))
ah, bh, ch_ = stepstats(hh, rows["sl_clean"], Lh)
hd = pd.DataFrame(dict(track=hh.track.to_numpy(), dspan=bh, dstart=ah))
print(pd.concat([tt.groupby("track").dspan.mean().rename("test_dspan"), hd.groupby("track").dspan.mean().rename("ho_dspan"),
                 tt.groupby("track").dstart.mean().rename("test_dstart"), hd.groupby("track").dstart.mean().rename("ho_dstart")], axis=1).round(2).to_string())

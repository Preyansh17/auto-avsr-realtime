import sys; sys.path.insert(0, "/scratch/pa2753/f1/work/lb_attr/stress")
from common import *
W_ = R / "work/lb_attr/stress"; E = R / "preds/end_stack"
tr, fo, h, L, tp, vm = setup()
ids = list(h.index); hh = h.loc[ids]; truth = tr.loc[ids]; tps = {c: tp[c] for c in ids}
def sc(p):
    r = pd.read_csv(p).set_index("clip_id").loc[ids] if p != "A1" else hh
    return score(r[BASE], truth, L, tps)[1]
O = {"A1": sc("A1"), "pa0": sc(E / "ho_rows_v4e.csv"), "pa1": sc(E / "ho_rows_v4r1.csv"), "sh": sc(W_ / "stack_h/stack_clean.csv"), "sl": sc(W_ / "stack_l/stack_clean.csv"),
     "sl_shm": sc(W_ / "stack_l/stack_shm.csv")}
trk = O["A1"].track.to_numpy()
al = {}
for d in ("align_seg2full", "align_seg1full", "align_seg4full"):
    a = pd.concat([pd.read_csv(f) for f in sorted((R / "preds" / d).glob("align_*.csv"))]).drop_duplicates(["clip_id", "role"])
    al[d] = a.set_index(["role", "clip_id"])
ov = pd.read_csv(E / "overlap_detect.csv"); ex = set(ov[ov.score >= 0.995].clip_id)
ch = pd.read_csv(R / "preds/test_chains/chains_test.csv"); an = set(pd.read_csv(R / "work/anchor_v4l/anchor_info_test.csv").clip_id)
bad = set()
for c, g in ch.groupby("chain"):
    if set(g.clip_id) & (ex | an): bad |= set(g.clip_id)
bad |= an
for cov in ("aff1", "pk_k5", "pke_k5", "affmed"):
    vh = np.mean([al[d].loc["ho"].reindex(ids)[cov].to_numpy() for d in al], axis=0)
    tid = [c for c in al["align_seg2full"].loc["test"].index if c not in ex and c not in bad]
    tid = [c for c in tid if c in set(al["align_seg1full"].loc["test"].index) and c in set(al["align_seg4full"].loc["test"].index)]
    vt = np.mean([al[d].loc["test"].reindex(tid)[cov].to_numpy() for d in al], axis=0)
    ttrk = al["align_seg2full"].loc["test"].reindex(tid).track.to_numpy()
    edges = np.quantile(np.r_[vh, vt], np.linspace(0, 1, 9)); edges[0] -= 1; edges[-1] += 1
    bh, bt = np.digitize(vh, edges) - 1, np.digitize(vt, edges) - 1
    ph = np.bincount(bh, minlength=8) / len(bh); pt = np.bincount(bt, minlength=8) / len(bt)
    print(f"== covariate {cov}: holdout mean {np.nanmean(vh):.3f} test-only mean {np.nanmean(vt):.3f}; bin share holdout {np.round(ph,2)} test-only {np.round(pt,2)}")
    w = (pt / np.maximum(ph, 1e-9))[bh]
    for name, (a_, b_) in {"path_audio RATE0 vs A1": ("pa0", "A1"), "stacker v4h vs pa0": ("sh", "pa0"), "v4l chain vs A1": ("sl", "A1"), "v4l shm vs A1": ("sl_shm", "A1")}.items():
        d = O[a_].score.to_numpy() - O[b_].score.to_numpy()
        # per-bin gain
        pb = [d[bh == k].mean() if (bh == k).any() else np.nan for k in range(8)]
        # reweighted track-weighted
        def tw(wv): return np.mean([np.average(d[trk == t], weights=wv[trk == t]) for t in np.unique(trk)])
        print(f"   {name:24s} plain {tw(np.ones_like(w)):+.4f}  reweighted-to-testonly {tw(w):+.4f}  (x20/23: {tw(np.ones_like(w))*20/23:+.4f} -> {tw(w)*20/23:+.4f})  per-bin gain {np.round(pb,3)}")

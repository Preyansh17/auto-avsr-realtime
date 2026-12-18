import sys; sys.path.insert(0, "/scratch/pa2753/f1/work/lb_attr/stress")
from common import *
W_ = R / "work/lb_attr/stress"; E = R / "preds/end_stack"
tr, fo, h, L, tp, vm = setup()
ids = list(h.index); hh = h.loc[ids]; truth = tr.loc[ids]; tps = {c: tp[c] for c in ids}
def sc(p):
    r = pd.read_csv(p).set_index("clip_id").loc[ids] if p != "A1" else hh
    return score(r[BASE], truth, L, tps)[1]
O = {"A1": sc("A1"), "pa0": sc(E / "ho_rows_v4e.csv"), "sh": sc(W_ / "stack_h/stack_clean.csv"), "sl": sc(W_ / "stack_l/stack_clean.csv")}
al = pd.concat([pd.read_csv(f) for f in sorted((R / "preds/align_seg2full").glob("align_*.csv"))]).drop_duplicates(["clip_id", "role"]).set_index(["role", "clip_id"]).loc["ho"].reindex(ids)
df = pd.DataFrame(dict(aff1=al.aff1.to_numpy(), trk=hh.track.to_numpy(), A1=O["A1"].score.to_numpy(), pa0=O["pa0"].score.to_numpy(), sh=O["sh"].score.to_numpy(), sl=O["sl"].score.to_numpy(),
                       e_end_A1=O["A1"].e_span.to_numpy(), e_end_sh=O["sh"].e_span.to_numpy(), es_A1=O["A1"].e_start.to_numpy(), es_sh=O["sh"].e_start.to_numpy()), index=ids)
df["d_sh_pa0"] = df.sh - df.pa0; df["d_pa0_A1"] = df.pa0 - df.A1
for lo, hi in ((0, .75), (.75, .8), (.8, .85), (.85, .9), (.9, 1.1)):
    m = (df.aff1 >= lo) & (df.aff1 < hi)
    print(f"aff1 [{lo},{hi}) n={m.sum():4d}  A1 {df.A1[m].mean():.4f} pa0-A1 {df.d_pa0_A1[m].mean():+.4f} stack-pa0 {df.d_sh_pa0[m].mean():+.4f}  median |e_span| A1 {df.e_end_A1[m].median():.1f} stack {df.e_end_sh[m].median():.1f}  A1 start err med {df.es_A1[m].median() if False else O['A1'].e_start[m.to_numpy()].median():.1f} stack {df.es_sh[m].median():.1f}")
print(df[df.aff1 < .8].sort_values("aff1").head(12)[["aff1", "trk", "A1", "pa0", "sh", "e_end_A1", "e_end_sh"]].round(3).to_string())

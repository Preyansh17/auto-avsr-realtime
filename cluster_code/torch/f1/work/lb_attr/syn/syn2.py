import sys; sys.path.insert(0, "/scratch/pa2753/f1/repo/src")
import numpy as np, pandas as pd
from pathlib import Path
from speed_from_map import resample
R = Path("/scratch/pa2753/f1"); DATA = R / "data"
ov = pd.read_csv(R / "preds/end_stack/overlap_detect.csv"); ex = set(ov[ov.score >= 0.995].clip_id)
ch = pd.read_csv(R / "preds/test_chains/chains_test.csv"); an = set(pd.read_csv(R / "work/anchor_v4l/anchor_info_test.csv").clip_id)
bad = set()
for c, g in ch.groupby("chain"):
    if set(g.clip_id) & (ex | an): bad |= set(g.clip_id)
bad |= an
L = {}
for d in ("align_seg2full", "align_seg1full", "align_seg4full"):
    a = pd.concat([pd.read_csv(f) for f in sorted((R / "preds" / d).glob("align_*.csv"))]).drop_duplicates(["clip_id", "role"])
    for t in a.track.unique():
        if t not in L: L[t] = resample(DATA, t)[1]
    Lv = a.track.map(L).to_numpy()
    wr = lambda x: (x + 0.5) % 1 - 0.5
    for K in (5,):
        ds = wr(a[f"fs_k{K}"].to_numpy() - a.fs_a1.to_numpy()) * Lv
        de = wr(a[f"fe_k{K}"].to_numpy() - a.fe_a1.to_numpy()) * Lv
        a["ds"], a["de"], a["dsp"] = ds, de, de - ds
        a["cls"] = np.where(a.role != "test", a.role, np.where(a.clip_id.isin(ex), "t_exact", np.where(a.clip_id.isin(bad), "t_touch", "t_only")))
        g = a.groupby("cls")
        print(d, "K", K)
        print(pd.DataFrame(dict(n=g.size(), ds_mean=g.ds.mean(), de_mean=g.de.mean(), dspan_mean=g.dsp.mean(), dspan_med=g.dsp.median(), dspan_absmean=g.dsp.apply(lambda s: s.abs().mean()),
                                pk=g[f"pk_k{K}"].mean(), pke=g[f"pke_k{K}"].mean(), nlaps=g.n_laps.mean(), aff1=g.aff1.mean(), affmed=g.affmed.mean())).round(3).to_string())
        # per-track dspan: ho vs t_only
        pt = a[a.cls.isin(["ho", "t_only", "oof"])].groupby(["cls", "track"]).dsp.mean().unstack(0).round(2)
        print(pt.to_string() if d == "align_seg2full" else "")

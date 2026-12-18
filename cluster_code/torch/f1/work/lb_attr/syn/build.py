import numpy as np, pandas as pd, hashlib
from pathlib import Path
R = Path("/scratch/pa2753/f1"); S = R / "preds/sub"; O = R / "work/lb_attr/syn"
COLS = [c for k in range(1, 7) for c in (f"x{k}", f"y{k}")]; BASE = ["fraction_start", "fraction_end"] + COLS
UN = {"2025_dutch", "2025_miami", "2025_são_paulo"}
v4m = pd.read_csv(S / "sub_v4m_anchor.csv").set_index("clip_id")
v4a = pd.read_csv(S / "sub_v4a_drive.csv").set_index("clip_id").loc[v4m.index]
pa = pd.read_csv(S / "sub_v4r_pa.csv").set_index("clip_id").loc[v4m.index]
print("md5 v4m file", hashlib.md5(open(S / "sub_v4m_anchor.csv", "rb").read()).hexdigest())
ov = pd.read_csv(R / "preds/end_stack/overlap_detect.csv"); ex = set(ov[ov.score >= 0.995].clip_id)
an = set(pd.read_csv(R / "work/anchor_v4l/anchor_info_test.csv").clip_id)
seen = v4m.index[~v4m.track.isin(UN)]
print("seen", len(seen), "exact rows equal v4a in v4m:", np.allclose(v4m.loc[list(ex)][BASE].to_numpy(), v4a.loc[list(ex)][BASE].to_numpy()))
# check pre-stack file sanity
tt = [c for c in seen if c not in ex and c not in an]
print("v4r_pa vs v4m on non-exact non-anchor seen: median |dfs| m-fraction", np.median(np.abs(pa.loc[tt].fraction_start - v4m.loc[tt].fraction_start)))
# A: v4m ends, v4a path points on seen non-exact rows
A = v4m.copy(); sel = [c for c in seen if c not in ex]
A.loc[sel, COLS] = v4a.loc[sel, COLS].to_numpy()
A.reset_index().to_csv(O / "cand_A_v4m_ends_v4a_path.csv", index=False, float_format="%.6f")
# B: low-aff gate
al = pd.concat([pd.concat([pd.read_csv(f) for f in sorted((R / "preds" / d).glob("align_*.csv"))]).drop_duplicates(["clip_id", "role"]).query("role=='test'").set_index("clip_id").aff1.rename(d) for d in ("align_seg2full", "align_seg1full", "align_seg4full")], axis=1).mean(1)
for thr in (0.70, 0.75, 0.78):
    low = [c for c in tt if al.get(c, 1.0) < thr]
    seam = [c for c in low if v4m.at[c, "fraction_end"] < v4m.at[c, "fraction_start"] or pa.at[c, "fraction_end"] < pa.at[c, "fraction_start"]]
    print(f"thr {thr}: low-aff non-exact non-anchor seen clips {len(low)} (seam-crossing skipped {len(seam)})")
low = [c for c in tt if al.get(c, 1.0) < 0.75 and not (v4m.at[c, "fraction_end"] < v4m.at[c, "fraction_start"] or pa.at[c, "fraction_end"] < pa.at[c, "fraction_start"])]
B = v4m.copy(); B.loc[low, BASE] = pa.loc[low, BASE].to_numpy()
B.reset_index().to_csv(O / "cand_B_v4m_stack_revert_aff075.csv", index=False, float_format="%.6f")
for n, d in (("A", A), ("B", B)):
    print(n, "rows", len(d), "nan", int(d[BASE].isna().sum().sum()), "changed rows vs v4m", int((np.abs(d[BASE].to_numpy() - v4m[BASE].to_numpy()).max(1) > 1e-9).sum()))
print("aff1 test-only share <0.75:", np.mean([al.get(c, 1) < 0.75 for c in tt]).round(3))

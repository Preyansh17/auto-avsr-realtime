"""O2 inputs: lap-vote A1 (A1_mlpe_chain_pp_lap25) in rebuild_inputs format. overlap_test.csv lives on burst only, so test rows
that v5m's a1_test took from the overlap copy are kept from v5m's a1_test (exact-footage 638 + rows equal to the v2 overlap bundle);
unseen rows (v4j) kept too. Every other seen test row takes the new A1."""
import sys
import pandas as pd
sys.path.insert(0, "/scratch/pa2753/f1/repo_b/src")
from submission import COLS, validate
R = "/scratch/pa2753/f1"; A = f"{R}/preds/A1_mlpe_chain_pp_lap25"; O = f"{R}/work/o2/inputs"
FC = ["f25", "f35", "f45", "f55", "f65", "f75"]
oof = pd.read_parquet(f"{A}/oof.parquet")
if "clip_id" not in oof.columns: oof = oof.reset_index().rename(columns={"index": "clip_id"})
oof = oof[(oof.fold >= 0) & (oof.fold <= 4)]
assert len(oof) == 13066 and oof[COLS[1:]].notna().all().all()
oof[["clip_id", "fold"] + COLS[1:]].to_csv(f"{O}/a1_oof.csv", index=False)
ho = pd.read_parquet(f"{A}/holdout.parquet")
if "clip_id" in ho.columns: ho = ho.set_index("clip_id")
assert len(ho) == 2174 and ho[COLS[1:] + FC].notna().all().all()
ho[COLS[1:] + FC].to_parquet(f"{O}/a1_holdout.parquet")
smp = pd.read_csv(f"{R}/data/sample_submission.csv")
old = pd.read_csv(f"{R}/work/v5m_torch/inputs/a1_test.csv").set_index("clip_id")
te = pd.read_parquet(f"{A}/test.parquet")
if "clip_id" in te.columns: te = te.set_index("clip_id")
te = te.reindex(old.index)[COLS[1:]]
c = COLS[2:]
j = pd.read_csv(f"{R}/preds/sub/sub_v4j_unseenstack.csv").set_index("clip_id")
seen = set(pd.read_csv(f"{R}/data/train.csv").track)
uns = set(j.index[~j.track.isin(seen)])
ex = set(pd.read_csv(f"{R}/work/v5m_torch/exact_footage_638.csv").clip_id)
v2 = pd.read_csv(f"{R}/bundle/sub_v2_a1_overlap_geo.csv").set_index("clip_id").reindex(old.index)
ovl = set(old.index[(old[c] - v2[c]).abs().max(axis=1) < 1e-4])
keep = uns | ex | ovl | set(te.index[te[c].isna().any(axis=1)])
new = old.copy()
use = [k for k in old.index if k not in keep]
new.loc[use, COLS[1:]] = te.loc[use, COLS[1:]]
print(f"test rows: new A1 {len(use)}, kept {len(keep)} (unseen {len(uns)}, exact {len(ex)}, v2-overlap {len(ovl)}); "
      f"track changed {(new.track != old.track).sum()}")
new = new.reindex(smp.clip_id).reset_index()
assert not new.isna().any().any()
new[COLS].to_csv(f"{O}/a1_test.csv", index=False, float_format="%.6f")
print("validator:", validate(pd.read_csv(f"{O}/a1_test.csv"), smp) or "OK")

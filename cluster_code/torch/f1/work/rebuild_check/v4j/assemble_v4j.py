"""Assemble a v4j-style submission from a NEW seen-rows file.

  python assemble_v4j.py <new_seen_sub.csv> <exact_footage_638.csv> <unseen_rows_v4j.csv> <out.csv> [sample_submission.csv]

  new_seen_sub.csv   full 10,440-row submission from the rebuilt v4h-equivalent (end stacker output); only its seen rows are used.
  exact_footage_638.csv  the 638 exact-footage seen test rows at their copied labels (= v4c = v3 values); overwrite the stacker rows.
  unseen_rows_v4j.csv    the 3,332 unseen-circuit rows (dutch, miami, sao paulo) of sub_v4j_unseenstack.csv, kept as they are.
Reproduces sub_v4j_unseenstack.csv byte for byte when new_seen_sub.csv = preds/end_stack/sub_v4h2_3align.csv.
Seen rows are rounded to 6 decimals (the original pipeline wrote them with %.6f); unseen rows are written at full precision.
"""
import io, sys
import pandas as pd, numpy as np
new_seen, exact_csv, unseen_csv, out = sys.argv[1:5]
sample = sys.argv[5] if len(sys.argv) > 5 else None
g = pd.read_csv(new_seen)
cols = [c for c in g.columns if c not in ("clip_id", "track")]
assert list(g.columns) == ["clip_id", "track", "fraction_start", "fraction_end"] + [f"{a}{k}" for k in range(1, 7) for a in "xy"]
e = pd.read_csv(exact_csv).set_index("clip_id")
u = pd.read_csv(unseen_csv).set_index("clip_id")
g = g.set_index("clip_id")
assert len(e) == 638 and len(u) == 3332
assert set(e.index) <= set(g.index) and set(u.index) <= set(g.index) and not (set(e.index) & set(u.index))
assert (g.loc[e.index, "track"] == e.track).all(), "track of an exact-footage clip differs from the new base"
assert (g.loc[u.index, "track"] == u.track).all(), "track of an unseen clip differs from the new base (A1 changed the circuit assignment)"
g.loc[e.index, cols] = e[cols]
# seen rows: round-trip through %.6f exactly like the original pipeline (f1b_build2.py)
seen = g.loc[g.index.difference(u.index)]
seen = pd.read_csv(io.StringIO(seen.reset_index().to_csv(index=False, float_format="%.6f"))).set_index("clip_id")
g.loc[seen.index, cols] = seen[cols]
g.loc[u.index, cols] = u[cols]  # unseen rows verbatim
g = g.reset_index()
assert not g.isna().any().any()
assert g.fraction_start.between(0, 1).all() and g.fraction_end.between(0, 1).all()
if sample:
    s = pd.read_csv(sample)
    assert (g.clip_id.to_numpy() == s.clip_id.to_numpy()).all(), "row order / ids differ from sample_submission"
g.to_csv(out, index=False)
print("wrote", out, g.shape, "| exact-footage rows", len(e), "| unseen rows", len(u), "| seen rows from new stacker", len(g) - len(e) - len(u))

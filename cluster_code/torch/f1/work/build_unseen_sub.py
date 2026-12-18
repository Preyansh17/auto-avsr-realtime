import sys
import numpy as np, pandas as pd
base, unseen, out = sys.argv[1:4]
b = pd.read_csv(base)
u = pd.read_csv(unseen).set_index("clip_id")
bi = b.set_index("clip_id")
cols = [c for c in u.columns if c != "track"]
assert set(u.index) <= set(bi.index), "unseen ids missing from base"
assert (bi.loc[u.index, "track"] == u.track).all(), "track mismatch"
old = bi.loc[u.index, cols].copy()
bi.loc[u.index, cols] = u[cols].to_numpy()
new = bi.reset_index()[b.columns]
assert len(new) == len(b) and (new.clip_id == b.clip_id).all()
assert not new.isna().any().any()
assert new.fraction_start.between(0, 1).all() and new.fraction_end.between(0, 1).all()
d = (bi.loc[u.index, "fraction_start"] - old.fraction_start + 0.5) % 1 - 0.5
rest = ~b.clip_id.isin(u.index)
diff = (new.loc[rest, cols].to_numpy(float) - b.loc[rest, cols].to_numpy(float))
print(f"replaced {len(u)} unseen rows; start shift (fraction) med {d.abs().median():.5f}; other rows max |diff| {np.abs(diff).max()}")
new.to_csv(out, index=False)
print("wrote", out, new.shape)

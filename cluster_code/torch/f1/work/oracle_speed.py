import numpy as np, pandas as pd
tel = pd.read_csv("data/train_telemetry.csv", usecols=["clip_id", "speed_mps"])
ids, sp = [], []
for c, g in tel.groupby("clip_id", sort=False):
    ids.append(c); sp.append(g.speed_mps.to_numpy(np.float32))
np.savez("preds/f1b_oracle/speed_tel.npz", clip_ids=np.array(ids), offsets=np.r_[0, np.cumsum([len(s) for s in sp])], speed=np.concatenate(sp).astype(np.float16))
print(len(ids))

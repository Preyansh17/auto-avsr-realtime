import numpy as np, pandas as pd
R = "/scratch/pa2753/f1"
a = np.load(f"{R}/preds/audio_speed/test_speed.npz")
b = np.load(f"{R}/preds/audio_adapt/adabn/test_speed.npz")
A = {k: a[k] for k in a.files}; B = {k: b[k] for k in b.files}
ids = A["clip_ids"]; assert (ids == B["clip_ids"]).all() and (A["split"] == B["split"]).all()
lab = pd.read_csv(f"{R}/work/audio_adapt/labels.csv").set_index("clip_id")
only = set(lab.index[lab.only == 1])
oa, ob = A["offsets"], B["offsets"]
segs, offs, nch, ratios = [], [0], 0, []
for i, c in enumerate(ids):
    va = A["speed"][oa[i]:oa[i+1]]
    if c in only:
        vb = B["speed"][ob[i]:ob[i+1]].astype(np.float64)
        r = A["speed"][oa[i]:oa[i+1]].astype(np.float64).sum() / vb.sum()
        v = (vb * r).astype(np.float16); nch += 1; ratios.append(r)
    else:
        v = va
    segs.append(v); offs.append(offs[-1] + len(v))
ratios = np.array(ratios)
print("clips replaced", nch, "of", len(ids), "| ratio median %.4f p5 %.4f p95 %.4f min %.4f max %.4f" % (np.median(ratios), *np.percentile(ratios, [5, 95]), ratios.min(), ratios.max()))
print("only==1 clips in npz split==1:", sum(1 for i,c in enumerate(ids) if c in only and A["split"][i]==1), "| in split 0:", sum(1 for i,c in enumerate(ids) if c in only and A["split"][i]==0))
np.savez(f"mixed_test_speed.npz", clip_ids=A["clip_ids"], split=A["split"], offsets=np.array(offs, dtype=np.int64), speed=np.concatenate(segs).astype(np.float16))
m = np.load("mixed_test_speed.npz")
print({k: (m[k].shape, m[k].dtype) for k in m.files})
# check: base-vs-mixed identical for non-only clips, same sum for only clips
mo = m["offsets"]; bad = 0; dl = []
for i, c in enumerate(ids):
    v = m["speed"][mo[i]:mo[i+1]]
    if c in only:
        dl.append(abs(v.astype(np.float64).sum()/A["speed"][oa[i]:oa[i+1]].astype(np.float64).sum()-1))
    else:
        bad += not np.array_equal(v, A["speed"][oa[i]:oa[i+1]])
print("non-only clips differing:", bad, "| only clips max rel sum diff %.4f" % max(dl), "| length diffs vs base on only:", sum(1 for i,c in enumerate(ids) if c in only and (mo[i+1]-mo[i])!=(oa[i+1]-oa[i])))

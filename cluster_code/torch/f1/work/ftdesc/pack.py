# Repack frame crops for transfer to burst: JPEG q80; holdout (fold -1) clips keep only the 6 path frames. 128 tar shards.
import sys, io, pickle, tarfile, numpy as np, pandas as pd, cv2
from multiprocessing import Pool
from pathlib import Path
R = Path("/scratch/pa2753/f1"); FR = R/"work/ftdesc/frames/train"; O = R/"work/ftdesc/pack"; O.mkdir(exist_ok=True)
tr = pd.read_csv(R/"data/train.csv").set_index("clip_id"); fo = pd.read_csv(R/"repo_b/splits/folds.csv").set_index("clip_id")
QS = np.array([.25,.35,.45,.55,.65,.75]); ids = sorted(p.stem for p in FR.glob("*.pkl")); NS = 128
def one(s):
    out = O/f"s{s:03d}.tar"
    with tarfile.open(str(out)+".tmp", "w") as tf:
        for c in ids[s::NS]:
            d = pickle.load(open(FR/f"{c}.pkl","rb"))
            keep = np.arange(len(d["idx"]))
            if fo.fold.get(c, 0) == -1:
                keep = np.nonzero(np.isin(d["idx"], np.round(QS*tr.duration_s[c]*50).astype(int)))[0]
            jp = [cv2.imencode(".jpg", cv2.imdecode(np.frombuffer(d["jpg"][i],np.uint8),1), [cv2.IMWRITE_JPEG_QUALITY,80])[1].tobytes() for i in keep]
            b = pickle.dumps({"idx": d["idx"][keep], "jpg": jp}); ti = tarfile.TarInfo(f"{c}.pkl"); ti.size = len(b); tf.addfile(ti, io.BytesIO(b))
    Path(str(out)+".tmp").rename(out); return s
if __name__ == "__main__":
    cv2.setNumThreads(1)
    with Pool(int(sys.argv[1])) as p:
        for s in p.imap_unordered(one, range(NS)): print("shard", s, flush=True)

"""A24 7.12: two-tile videos, real clip | C4 one seed, for the conf40 sentences. CPU, devcrop env. Cluster only (patient frames).
Real tile = square of side min(W, H) round the real clip's median mouth centre (the same framing rule as the LTX first
frame), sampled on the devcrop 25 fps timeline; C4 tile = the whole generated 768 frame. Both at 384 px, labelled with WER.
Output a24/conf/pair/<sid>_real_c4s<seed>.mp4.
usage: conf_pair.py SEED sid [sid ...]"""
import json, os, sys
seed, sids = sys.argv[1], sys.argv[2:]
sys.argv = sys.argv[:1] + ["none"]
import importlib.util
spec = importlib.util.spec_from_file_location("s3", os.path.join(os.path.dirname(os.path.abspath(__file__)), "s3.py"))
S3 = importlib.util.module_from_spec(spec); spec.loader.exec_module(S3)  # "none" mode: defs only
import av, cv2, numpy as np

SV = S3.SV; C = f"{SV}/a24/conf"; O = f"{C}/pair"; os.makedirs(O, exist_ok=True)
jl = S3.jl; SIDE = 384
items = {r["sid"]: r for r in jl(f"{C}/gate/items.jsonl")}
real_id = {r["sid"]: r["real_id"] for r in jl(f"{C}/g4/a/items.jsonl")}
G = os.environ.get("PAIR_GEN", f"{C}/c4_s{seed}"); GL = os.environ.get("PAIR_LABEL", "C4")
ok = {}
for r in sorted(jl(f"{G}/check.jsonl"), key=lambda r: r["seed"]):
    if r["ok"]:
        ok.setdefault(r["sid"], r)
W = {r["take_id"]: r["wer_cap1"] for r in jl(f"{G}/g5/a/judge.jsonl")}
Wr = {r["take_id"]: r["wer_cap1"] for r in jl(f"{C}/g4/real_a/judge.jsonl")}


def real_face(video, npz):
    z = np.load(npz, allow_pickle=True); pts, miss, tz = z["points"], z["missing"].astype(bool), z["pts"]
    fr = []
    with av.open(video) as c:
        first = None
        for n, f in enumerate(c.decode(video=0)):
            t = float(f.time if f.time is not None else n / 30.); first = t if first is None else first
            fr.append((t - first, f.to_ndarray(format="bgr24")))
    ts = np.array([t for t, _ in fr]); H, Wd = fr[0][1].shape[:2]; s = min(H, Wd)
    c0 = np.median(pts[~miss][:, 8:28].mean(1), 0)
    x0 = int(round(min(max(c0[0] - s / 2, 0), Wd - s))); y0 = int(round(min(max(c0[1] - s / 2, 0), H - s)))
    return [cv2.resize(fr[int(np.argmin(np.abs(ts - (tz[k] - tz[0]))))][1][y0:y0 + s, x0:x0 + s], (SIDE, SIDE),
                       interpolation=cv2.INTER_AREA) for k in range(len(tz))]


MOUTH = os.environ.get("PAIR_MODE") == "mouth"  # mouth crops only: row 1 colour mouth (raw_roi), row 2 devcrop grey 96
for sid in sids:
    rid = real_id[sid]
    if MOUTH:
        rn, gn = f"{SV}/t2m2/crops/npz/{rid}.npz", f"{G}/npz/{sid}.npz"
        lab = [f"real  WER {Wr.get(sid, float('nan')):.2f}", f"{GL} seed {seed}  WER {W.get(sid, float('nan')):.2f}"]
        top = S3.tile_strip([S3.raw_roi(S3.pool[rid]["video"], rn), S3.raw_roi(ok[sid]["path"], gn)], lab, 256)
        bot = S3.tile_strip([S3.u8(rn), S3.u8(gn)], ["real (judge view 96 grey)", f"{GL} seed {seed} (judge view)"], 256)
        T = max(len(top), len(bot))
        S3.write([np.concatenate([top[min(t, len(top) - 1)], bot[min(t, len(bot) - 1)]], 0) for t in range(T)],
                 f"{O}/{sid}_mouth_real_{GL.lower()}s{seed}.mp4", 16)
        print(sid, items[sid]["text"], flush=True); continue
    real = real_face(S3.pool[rid]["video"], f"{SV}/t2m2/crops/npz/{rid}.npz")
    with av.open(ok[sid]["path"]) as c:
        gen = [cv2.resize(f.to_ndarray(format="bgr24"), (SIDE, SIDE), interpolation=cv2.INTER_AREA) for f in c.decode(video=0)]
    S3.write(S3.tile_strip([real, gen], [f"real  WER {Wr.get(sid, float('nan')):.2f}", f"{GL} seed {seed}  WER {W.get(sid, float('nan')):.2f}"], SIDE),
             f"{O}/{sid}_real_{GL.lower()}s{seed}.mp4", 16)
    print(sid, items[sid]["text"], flush=True)

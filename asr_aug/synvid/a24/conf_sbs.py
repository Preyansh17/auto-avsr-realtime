"""A24 7.12: side-by-side videos for the conf40 confirmation set (40 sentences never used for selection). CPU, devcrop env.
Reuses a24/s3.py's tiling. Per conf40 sentence, three mp4s in a24/conf/sbs (cluster only, patient frames):
  crop96  devcrop grey 96x96 (what USR 2.0 sees): real | zero-shot s1, s3, s5 | C4 s1, s3, s5
  raw     mouth square of the raw frame, 256 px: real | zero-shot s1 | C4 s1, s3
  full    whole generated 768x768 frame at 384 px: first frame given to LTX (still) | zero-shot s1 | C4 s1
Tile labels carry the clip's WER (USR judge, capped at 1). Also writes index.md (sentence, per-run WER) and
contact.png (frame at 40 % of each crop96 clip, one row per sentence).
usage: conf_sbs.py [sid ...]   (default: all 40)"""
import json, os, sys
sys.argv, _args = sys.argv[:1] + ["none"], sys.argv[1:]
import importlib.util
spec = importlib.util.spec_from_file_location("s3", os.path.join(os.path.dirname(os.path.abspath(__file__)), "s3.py"))
S3 = importlib.util.module_from_spec(spec); spec.loader.exec_module(S3)  # "none" mode: defs only
import av, cv2, numpy as np

SV = S3.SV; C = f"{SV}/a24/conf"; O = f"{C}/sbs"; os.makedirs(O, exist_ok=True)
jl = S3.jl
items = jl(f"{C}/gate/items.jsonl")
real_id = {r["sid"]: r["real_id"] for r in jl(f"{C}/g4/a/items.jsonl")}
RUNS = [("zero-shot s1", f"{C}/zs_s1_a100"), ("zero-shot s3", f"{C}/zs_s3"), ("zero-shot s5", f"{C}/zs_s5_a100"),
        ("C4 s1", f"{C}/c4_s1"), ("C4 s3", f"{C}/c4_s3"), ("C4 s5", f"{C}/c4_s5")]
RAW = ["zero-shot s1", "C4 s1", "C4 s3"]
FULL = ["zero-shot s1", "C4 s1"]


def kept(G):
    ok = {}
    for r in sorted(jl(f"{G}/check.jsonl"), key=lambda r: r["seed"]):
        if r["ok"]:
            ok.setdefault(r["sid"], r)
    return ok


def full(video, side=384):
    with av.open(video) as c:
        return [cv2.resize(f.to_ndarray(format="bgr24"), (side, side), interpolation=cv2.INTER_AREA) for f in c.decode(video=0)]


Kp = {lab: kept(G) for lab, G in RUNS}
W = {lab: {r["take_id"]: r["wer_cap1"] for r in jl(f"{G}/g5/a/judge.jsonl")} for lab, G in RUNS}
Wr = {r["take_id"]: r["wer_cap1"] for r in jl(f"{C}/g4/real_a/judge.jsonl")}
f2 = lambda x: "" if x is None else f"{x:.2f}"
sids = _args or [it["sid"] for it in items]
idx = ["| sid | sentence | real | " + " | ".join(l for l, _ in RUNS) + " |", "|---" * (len(RUNS) + 3) + "|"]
rows = []
for it in items:
    sid = it["sid"]
    if sid not in sids:
        continue
    rid = real_id[sid]; rnpz = f"{SV}/t2m2/crops/npz/{rid}.npz"
    seqs = [S3.u8(rnpz)]; labs = [f"real {f2(Wr.get(sid))}"]
    raws = [S3.raw_roi(S3.pool[rid]["video"], rnpz)]; rl = ["real"]
    ff = cv2.resize(cv2.imread(it["first_frame"]), (384, 384), interpolation=cv2.INTER_AREA)
    fulls, fl = [], ["first frame (input)"]
    for lab, G in RUNS:
        p = f"{G}/npz/{sid}.npz"
        if sid in Kp[lab] and os.path.exists(p):
            seqs.append(S3.u8(p)); labs.append(f"{lab} {f2(W[lab].get(sid))}")
            if lab in RAW:
                raws.append(S3.raw_roi(Kp[lab][sid]["path"], p)); rl.append(f"{lab} {f2(W[lab].get(sid))}")
            if lab in FULL:
                fulls.append(full(Kp[lab][sid]["path"])); fl.append(f"{lab} {f2(W[lab].get(sid))}")
    S3.write(S3.tile_strip(seqs, labs, 192), f"{O}/{sid}_crop96.mp4", 12)
    S3.write(S3.tile_strip(raws, rl, 256), f"{O}/{sid}_raw.mp4", 16)
    n = max(len(x) for x in fulls)
    S3.write(S3.tile_strip([[ff] * n] + fulls, fl, 384), f"{O}/{sid}_full.mp4", 16)
    st = S3.tile_strip(seqs, labs, 192); rows.append(st[int(0.4 * len(st))])
    idx.append(f"| {sid} | {it['text']} | {f2(Wr.get(sid))} | " + " | ".join(f2(W[l].get(sid)) for l, _ in RUNS) + " |")
    print(sid, labs, flush=True)
open(f"{O}/index.md", "w").write("\n".join(idx) + "\n")
if rows:
    w = max(r.shape[1] for r in rows)
    cv2.imwrite(f"{O}/contact.png", np.concatenate([np.pad(r, ((0, 0), (0, w - r.shape[1]), (0, 0))) for r in rows]))

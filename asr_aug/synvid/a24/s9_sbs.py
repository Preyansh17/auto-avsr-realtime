"""A24 S9 (PLAN.md 7.3 S9): representative same-sentence side-by-side videos for the final comparison. CPU, devcrop env.
Reuses a24/s3.py's tiling (s3.py sbs layout). Per heldout30 sentence, two mp4s in a24/s9/sbs (cluster only, patient frames):
  crop96  devcrop grey 96x96 (what USR 2.0 sees), one tile per run: real | zero-shot seeds 1, 3 | K1a one-stage | S5 artic |
          S8a vidonly all | S8b vidonly iPhone | C3 S8b+artic+CRF0 | C4 S8b+one-stage (LoRAs at step 2000; seed 1);
          a run missing that sentence is left out
  raw     mouth-centred square of the raw generated frame, 256 px: real | zero-shot | K1a | S5 artic | S8b
Tile labels carry the clip's WER (judge, capped at 1). Also writes a24/s9/sbs/index.md (sentence, per-run WER).
usage: s9_sbs.py [sid ...]   (default: all 30)"""
import json, os, sys
sys.argv, _args = sys.argv[:1] + ["none"], sys.argv[1:]
import importlib.util
spec = importlib.util.spec_from_file_location("s3", os.path.join(os.path.dirname(os.path.abspath(__file__)), "s3.py"))
S3 = importlib.util.module_from_spec(spec); spec.loader.exec_module(S3)  # "none" mode: defs only

SV = S3.SV; A = f"{SV}/a24"; O = f"{A}/s9/sbs"; os.makedirs(O, exist_ok=True)
jl = S3.jl
RUNS = [("zero-shot s1", f"{SV}/a21/ltx"), ("zero-shot s3", f"{A}/s4/seed3"), ("K1a 1-stage s1", f"{A}/k/k1a"),
        ("S5 artic s1", f"{A}/s5/artic"), ("S8a all s1", f"{A}/s8/gen_all_s2000"), ("S8b iPhone s1", f"{A}/s8/gen_iphone_s2000"),
        ("C3 S8b+artic s1", f"{A}/c/c3_s1"), ("C4 S8b+1st s1", f"{A}/c/c4_s1")]
RAW = ["zero-shot s1", "K1a 1-stage s1", "S5 artic s1", "S8b iPhone s1"]


def kept(G):
    ok = {}
    for r in sorted(jl(f"{G}/check.jsonl") if os.path.exists(f"{G}/check.jsonl") else [], key=lambda r: r["seed"]):
        if r["ok"]:
            ok.setdefault(r["sid"], r)
    return ok


Kp = {lab: kept(G) for lab, G in RUNS}
W = {lab: {r["take_id"]: r["wer_cap1"] for r in (jl(f"{G}/g5/a/judge.jsonl") if os.path.exists(f"{G}/g5/a/judge.jsonl") else [])} for lab, G in RUNS}
Wr = {r["take_id"]: r["wer_cap1"] for r in jl(f"{SV}/a21/ltx/g5/real_a/judge.jsonl")} if os.path.exists(f"{SV}/a21/ltx/g5/real_a/judge.jsonl") else {}
sids = _args or [it["sid"] for it in S3.items]
idx = ["| sid | sentence | real | " + " | ".join(l for l, _ in RUNS) + " |", "|---" * (len(RUNS) + 3) + "|"]
for it in S3.items:
    sid = it["sid"]
    if sid not in sids:
        continue
    rid = S3.real_id[sid]; wr = Wr.get(sid)
    seqs = [S3.u8(f"{SV}/t2m2/crops/npz/{rid}.npz")]; labs = ["real" + (f" {wr:.2f}" if wr is not None else "")]
    raws = [S3.raw_roi(S3.pool[rid]["video"], f"{SV}/t2m2/crops/npz/{rid}.npz")]; rl = ["real (raw)"]
    for lab, G in RUNS:
        p = f"{G}/npz/{sid}.npz"
        if sid in Kp[lab] and os.path.exists(p):
            w = W[lab].get(sid); seqs.append(S3.u8(p)); labs.append(lab + (f" {w:.2f}" if w is not None else ""))
            if lab in RAW:
                raws.append(S3.raw_roi(Kp[lab][sid]["path"], p)); rl.append(lab)
    S3.write(S3.tile_strip(seqs, labs, 192), f"{O}/{sid}_crop96.mp4", 12)
    S3.write(S3.tile_strip(raws, rl, 256), f"{O}/{sid}_raw.mp4", 16)
    f = lambda x: "" if x is None else f"{x:.2f}"
    idx.append(f"| {sid} | {it['text']} | {f(wr)} | " + " | ".join(f(W[l].get(sid)) for l, _ in RUNS) + " |")
    print(sid, labs, flush=True)
open(f"{O}/index.md", "w").write("\n".join(idx) + "\n")

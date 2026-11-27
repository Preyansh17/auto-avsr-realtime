"""A21 step 5 (README A21, arm F): phone-like re-capture of the real training clips.
  a21_rawaug.py manifest   the 570 unique a20_R_train clips -> a21/F/devcrop_manifest.jsonl (id, raw source video)
  a21_rawaug.py rows       devcrop --rawaug npz -> a21/man/F.jsonl (extra-train rows, domain rawaug) + a21/F/report.json
A clip is kept if its augmented crop exists and has <= 5 % missing frames."""
import json, os, sys
import numpy as np

SV = "/scratch/pa2753/synvid"; F = f"{SV}/a21/F"; os.makedirs(F, exist_ok=True)
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
train = {}
for r in jl(f"{SV}/a20/split/roles/a20_R_train.jsonl"):
    train.setdefault(r["take_id"], r)
if sys.argv[1] == "manifest":
    rows = [r for r in jl(f"{SV}/t2m2/pool/devcrop_manifest.jsonl") if r["id"] in train]
    assert len(rows) == len(train) == 570, (len(rows), len(train))
    open(f"{F}/devcrop_manifest.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in rows)); print(len(rows))
else:
    out, drop, fr = [], [], []
    for tid, r in sorted(train.items()):
        p = f"{F}/npz/{tid}.npz"
        if not os.path.exists(p):
            drop.append(tid); continue
        with np.load(p, allow_pickle=True) as z:
            miss = float(z["missing"].astype(bool).mean()); n = len(z["gray96"])
        with np.load(r["video_path"], allow_pickle=True) as z:
            n0 = len(z["gray96"])
        if miss > 0.05 or n != n0:
            drop.append(tid); continue
        fr.append(n)
        out.append(dict(id=f"f__{tid}", take_id=f"f__{tid}", rel_path=f"f__{tid}.npz", domain="rawaug", raw_sentence=r["raw_sentence"],
                        transcript=r["transcript"], norm=r["norm"], video_path=p))
    open(f"{SV}/a21/man/F.jsonl", "w").write("".join(json.dumps(x) + "\n" for x in out))
    rep = dict(train_unique=len(train), kept=len(out), dropped=len(drop), dropped_ids=drop[:40], frames=int(sum(fr)))
    json.dump(rep, open(f"{F}/report.json", "w"), indent=1); print(json.dumps(rep))

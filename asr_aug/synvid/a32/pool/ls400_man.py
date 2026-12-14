"""PLAN 8.3.9 LS-400 control manifests (any python3, seconds): a25/man/x1200_v7h<f>.jsonl (C2, kept rows) restricted to x5000 order < 400
(= C2 chunks c00-c03, the LV-400 sentences) -> a25/man/x400_v7h<f>.jsonl (domain renamed). Counts -> a32/pool/ls400_man.json."""
import json
SV = "/scratch/pa2753/synvid"; jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
order = {r["xid"]: i for i, r in enumerate(jl(f"{SV}/a22/x/x5000.jsonl"))}; rep = {}
for f in (1, 2):
    src = jl(f"{SV}/a25/man/x1200_v7h{f}.jsonl"); name = f"x400_v7h{f}"
    sel = [{**r, "domain": name} for r in src if order[r["id"]] < 400]
    assert all(f"/gen_F{f}_c0" in r["video_path"] and int(r["video_path"].split("/gen_F")[1][3:5]) < 4 for r in sel), f
    open(f"{SV}/a25/man/{name}.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in sel))
    rep[name] = dict(rows=len(sel), of=400, kept_frac=round(len(sel) / 400, 4), source_rows=len(src))
open(f"{SV}/a32/pool/ls400_man.json", "w").write(json.dumps(rep, indent=1) + "\n"); print(json.dumps(rep))

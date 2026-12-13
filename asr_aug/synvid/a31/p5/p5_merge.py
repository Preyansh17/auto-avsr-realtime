"""PLAN 7.31.8 P5 merge: per-chunk manifests a21/man/xg_v7p5_c00..c37.jsonl -> a25/man/p5_v7.jsonl (P5 kept rows, P5 order) and
a25/man/x5k_v7.jsonl = x1200_v7 rows + p5_v7 rows (7.24.4 pool). Stop: P5 keeps < 60 % of 3,800 -> exit 3 (no training). Counts only."""
import json, sys
SV = "/scratch/pa2753/synvid"; M = f"{SV}/a21/man"
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
P = jl(f"{SV}/a31/p5/p5_3800.jsonl"); order = {"p5_" + r["pid"]: i for i, r in enumerate(P)}; src = {"p5_" + r["pid"]: r["src"] for r in P}
rows = [r for k in range(38) for r in jl(f"{M}/xg_v7p5_c{k:02d}.jsonl")]
ids = [r["id"] for r in rows]; assert len(ids) == len(set(ids)) and all(i in order for i in ids)
rows.sort(key=lambda r: order[r["id"]]); x12 = jl(f"{SV}/a25/man/x1200_v7.jsonl")
open(f"{SV}/a25/man/p5_v7.jsonl", "w").write("".join(json.dumps({**r, "domain": "p5_v7"}) + "\n" for r in rows))
open(f"{SV}/a25/man/x5k_v7.jsonl", "w").write("".join(json.dumps({**r, "domain": "x5k_v7"}) + "\n" for r in x12 + rows))
from collections import Counter
rep = dict(p5_kept=len(rows), of=3800, frac=round(len(rows) / 3800, 3), by_src=dict(Counter(src[r["id"]] for r in rows)),
           x1200_v7=len(x12), x5k_v7=len(x12) + len(rows))
open(f"{SV}/a31/p5/merge.json", "w").write(json.dumps(rep, indent=1) + "\n"); print(json.dumps(rep))
sys.exit(3 if len(rows) < 0.6 * 3800 else 0)

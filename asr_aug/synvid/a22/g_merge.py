"""PLAN 7.22 G: per-chunk manifests a21/man/xg_<GEN>_c00..c11.jsonl -> D synthetic pools in a25/man:
  x532_<GEN>.jsonl   rows whose sid is in X[:532]   (D30-532, same sentence count as the V4 pool of A24/A25)
  x1200_<GEN>.jsonl  rows whose sid is in X[:1200]  (D30-1.2k primary, D10, DC, dbn)
Sentences dropped by the label check / devcrop screen are just missing (reported). Counts only. usage: g_merge.py GEN"""
import json, sys
GEN = sys.argv[1]; SV = "/scratch/pa2753/synvid"; M = f"{SV}/a21/man"
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
X = jl(f"{SV}/a22/x/x5000.jsonl"); order = {r["xid"]: i for i, r in enumerate(X)}
rows = [r for k in range(12) for r in jl(f"{M}/xg_{GEN}_c{k:02d}.jsonl")]
ids = [r["id"] for r in rows]; assert len(ids) == len(set(ids)) and all(i in order for i in ids)
rep = {"generated_kept": len(rows)}
for name, n in ((f"x532_{GEN}", 532), (f"x1200_{GEN}", 1200)):
    sel = sorted((r for r in rows if order[r["id"]] < n), key=lambda r: order[r["id"]])
    open(f"{SV}/a25/man/{name}.jsonl", "w").write("".join(json.dumps({**r, "domain": name}) + "\n" for r in sel))
    rep[name] = dict(rows=len(sel), of=n, src={s: sum(X[order[r["id"]]]["src"] == s for r in sel) for s in ("SBCSAE", "TM1")})
print(json.dumps(rep))

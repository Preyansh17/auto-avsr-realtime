"""PLAN 7.31.6 C2X (copy of a27/c2_merge.py, GEN v7x<f>, report a31/c2x/merge_F<f>.json). Original PLAN 7.27 C2: per-chunk manifests a21/man/xg_v7h<f>_c00..c11.jsonl -> a25/man/x1200_v7h<f>.jsonl (rows in X order, as
a22/g_merge.py for x1200_v7). QA stop: kept < 0.60 x 1200 -> exit 3 (the trainings are afterok on this job). Also reports
the kept count of the MacBook control corpus x1200_v7 and the sentences kept in both. Counts only. usage: c2_merge.py <f>"""
import json, sys
F = int(sys.argv[1]); assert F in (1, 2); GEN = f"v7x{F}"; SV = "/scratch/pa2753/synvid"; M = f"{SV}/a21/man"
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
X = jl(f"{SV}/a22/x/x5000.jsonl"); order = {r["xid"]: i for i, r in enumerate(X)}
rows = [r for k in range(12) for r in jl(f"{M}/xg_{GEN}_c{k:02d}.jsonl")]
ids = [r["id"] for r in rows]; assert len(ids) == len(set(ids)) and all(i in order for i in ids)
sel = sorted((r for r in rows if order[r["id"]] < 1200), key=lambda r: order[r["id"]]); name = f"x1200_{GEN}"
ctl = {r["id"] for r in jl(f"{SV}/a25/man/x1200_v7.jsonl")}
rep = dict(fold=F, rows=len(sel), of=1200, kept_frac=round(len(sel) / 1200, 4), control_x1200_v7=len(ctl),
           both=len(ctl & {r["id"] for r in sel}), src={s: sum(X[order[r["id"]]]["src"] == s for r in sel) for s in ("SBCSAE", "TM1")})
print(json.dumps(rep))
if len(sel) < 0.60 * 1200:
    print(f"C2X QA STOP: fold {F} kept {len(sel)} / 1200 < 60 %"); sys.exit(3)
open(f"{SV}/a25/man/{name}.jsonl", "w").write("".join(json.dumps({**r, "domain": name}) + "\n" for r in sel))
open(f"{SV}/a31/c2x/merge_F{F}.json", "w").write(json.dumps(rep, indent=1) + "\n")

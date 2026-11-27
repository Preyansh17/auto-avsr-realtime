"""A24 7.17 dose ladder: per-chunk manifests -> arm manifests. usr2 env, CPU.
Chunk k was generated into a24/dose/gen_c<k> and turned into a21/man/v4new_c<k>.jsonl by a21_post.py train (label-verified
by whisper, devcrop missing <= 5 %). Then:
  v4s227 = a21/man/v4s100.jsonl (97 rows) + new rows with sid a24k_*  (known-word sentences)
  v4s570 = v4s227 + new rows with sid a24n_*                            (new-word sentences)
domain set to the arm name. Report per arm: rows, sentences dropped. usage: dose_merge.py C"""
import json, sys
C = int(sys.argv[1]); M = "/scratch/pa2753/synvid/a21/man"
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
new = [r for k in range(C) for r in jl(f"{M}/v4new_c{k}.jsonl")]
base = jl(f"{M}/v4s100.jsonl")
arms = {"v4s227": base + [r for r in new if r["id"].startswith("a24k_")]}
arms["v4s570"] = arms["v4s227"] + [r for r in new if r["id"].startswith("a24n_")]
rep = {}
for a, rows in arms.items():
    ids = [r["id"] for r in rows]; assert len(ids) == len(set(ids)), a
    open(f"{M}/{a}.jsonl", "w").write("".join(json.dumps({**r, "domain": a}) + "\n" for r in rows))
    rep[a] = dict(rows=len(rows), s100=sum(i.startswith("a21s_") for i in ids), k=sum(i.startswith("a24k_") for i in ids),
                  n=sum(i.startswith("a24n_") for i in ids))
print(json.dumps(rep))

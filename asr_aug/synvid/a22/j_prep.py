"""PLAN 7.22 B: split for judge J = Tianyu's a25 split with every training row whose normalised text is a B70 benchmark
sentence (heldout30 a21/gate + conf40 a24/conf/gate) removed. Only the three training roles change; val65 and the test
roles are symlinked unchanged. Writes a22/splitJ/roles and a22/splitJ/prep.json (counts + sha256, no text)."""
import hashlib, json, os, re
from pathlib import Path

SV = Path("/scratch/pa2753/synvid"); src = SV / "a25/split/roles"; dst = SV / "a22/splitJ/roles"; dst.mkdir(parents=True, exist_ok=True)
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
N = lambda t: " ".join(re.sub(r"[^a-z' ]", " ", t.lower()).split())
B = {N(r["text"]) for f in ("a21/gate/items.jsonl", "a24/conf/gate/items.jsonl") for r in jl(SV / f)}
assert len(B) == 70, len(B)
rep = dict(b70=len(B), b70_sha=hashlib.sha256("\n".join(sorted(B)).encode()).hexdigest(), roles={})
for f in sorted(src.glob("*.jsonl")):
    out = dst / f.name
    if out.exists() or out.is_symlink(): out.unlink()
    if f.stem in ("t_s3_train", "t_s3ov_train", "t_real_all"):
        rows = jl(f); keep = [r for r in rows if N(r.get("transcript") or r.get("raw_sentence") or "") not in B]
        out.write_text("".join(json.dumps(r) + "\n" for r in keep))
        hit = {N(r.get("transcript") or "") for r in rows} & B
        rep["roles"][f.stem] = dict(rows=len(rows), kept=len(keep), removed=len(rows) - len(keep), b70_texts_hit=len(hit))
    else:
        os.symlink(f, out); rep["roles"][f.stem] = "symlink"
rep["b70_texts_in_any_train_role"] = len({N(r.get("transcript") or "") for s in ("t_s3_train", "t_s3ov_train", "t_real_all")
                                          for r in jl(src / f"{s}.jsonl")} & B)
(dst.parent / "prep.json").write_text(json.dumps(rep, indent=1) + "\n"); print(json.dumps(rep, indent=1))

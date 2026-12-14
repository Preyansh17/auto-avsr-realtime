"""PLAN 7.26 test57 rule: the B training manifest shares 0 clips (take_id / id) and 0 normalised sentences with a21_v34_test
(test57), and 0 sentences with in-home / val65 / OOV50 / s3ov_test53 / s3_test30. Exit 3 on any overlap. Counts only.
usage: b_check.py <manifest.jsonl>"""
import json, re, sys
SV = "/scratch/pa2753/synvid"; R = f"{SV}/a25/split/roles"
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
norm = lambda t: " ".join(re.sub(r"[^a-z' ]", " ", (t or "").lower().replace("-", " ")).split())
txt = lambda r: norm(r.get("transcript") or r.get("raw_sentence"))
ids = lambda r: {str(r.get(k)) for k in ("take_id", "id", "rel_path") if r.get(k)} | {str(r.get("rel_path", "")).split("/")[-1].removesuffix(".npz")}
M = jl(sys.argv[1]); t57 = jl(f"{R}/a21_v34_test.jsonl")
mid = set().union(*(ids(r) for r in M)) - {""}; tid = set().union(*(ids(r) for r in t57)) - {""}
rep = dict(manifest=len(M), test57=len(t57), shared_clip_ids=len(mid & tid), shared_sentences_test57=len({txt(r) for r in M} & {txt(r) for r in t57}))
for f in ("a20_home", "t_val65", "a19_s3_oov", "a19_s3ov_test", "a19_s3_test"):
    rep[f"shared_sentences_{f}"] = len({txt(r) for r in M} & {txt(r) for r in jl(f"{R}/{f}.jsonl")})
print(json.dumps(rep)); sys.exit(3 if any(v for k, v in rep.items() if k.startswith("shared")) else 0)

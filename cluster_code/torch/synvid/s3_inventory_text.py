"""Text overlap of semg3 sources with our s3/s3ov roles (cluster only)."""
import glob, json, os, re
B = "/scratch/th3482/Dysarthric_ASR/data/patients"; S = f"{B}/splits"
n = lambda t: re.sub(r"\s+", " ", re.sub(r"[^a-z' ]", " ", (t or "").lower().replace("-", " "))).strip()
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
roles = {os.path.basename(f)[:-6]: {n(r.get("transcript") or r.get("raw_sentence")) for r in jl(f)}
         for f in glob.glob(f"{S}/LATEST_combined/roles/s3*.jsonl") if not os.path.basename(f).startswith(("s3cd", "s3cm"))}
allours = set().union(*roles.values())
src = {"v3.3": [n(r["text"]) for r in jl(f"{B}/semg3/sessions/2026-10-22_openvocab-v3.3/meta/hpc_package_20261107/samples_v33.jsonl")],
       "v3.4": [n(r["text"]) for r in jl(f"{B}/semg3/sessions/2026-10-28_openvocab-v3.4/manifest.jsonl")],
       "real117": [n(r["transcript"]) for r in jl(f"{S}/LATEST_s3deliver/roles/dc_real_all.jsonl")],
       "home193": [n(r["transcript"]) for r in jl(f"{S}/semg3_opt_20261108_v1/roles/dc_home_all.jsonl")]}
for k, v in src.items():
    print(k, "n", len(v), "distinct", len(set(v)), "text in any of our s3/s3ov roles", sum(t in allours for t in v),
          {r: sum(t in s for t in v) for r, s in sorted(roles.items()) if sum(t in s for t in v)})

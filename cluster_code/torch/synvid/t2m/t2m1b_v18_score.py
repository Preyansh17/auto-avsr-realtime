"""Score v1.8 predictions for t2m roles -> t2m/v18_scores.json. Cluster only."""
import json, sys
sys.path.insert(0, "/scratch/pa2753/synvid/code")
from gate_vid import norm, ed
T = "/scratch/pa2753/synvid/t2m/step1b"; V = f"{T}/v18"; out = {}
for name in ("a", "b", "c", "a_real", "c_real"):
    role = f"t2m_{name}"
    P = json.load(open(f"{V}/run/evaluation/{role}.predictions.json"))
    if isinstance(P, dict):
        P = P.get("predictions", P.get("items", list(P.values())))
    by = {str(p.get("rel_path")): p for p in P}
    rows = [json.loads(l) for l in open(f"{V}/roles/{role}.jsonl")]
    E = N = 0; caps = []
    for r in rows:
        h = by[str(r["rel_path"])]["prediction"] if str(r["rel_path"]) in by else ""
        R = norm(r["raw_sentence"]).split(); e = ed(R, norm(h).split()); E += e; N += len(R); caps.append(min(1, e / max(1, len(R))))
    out[name] = dict(n=len(rows), pooled_wer=100 * E / N, capmean=sum(caps) / len(caps))
json.dump(out, open(f"{T}/v18_scores.json", "w"), indent=1); print(out)

"""Score v1.8 predictions per role: pooled WER, mean capped WER, WER-0 share, template leak. Cluster only."""
import json, sys
sys.path.insert(0, "/scratch/pa2753/synvid/code")
from gate_vid import wer, norm, ed
run, roles = sys.argv[1], sys.argv[2]
for role in sys.argv[3:]:
    P = json.load(open(f"{run}/evaluation/{role}.predictions.json"))
    if isinstance(P, dict):
        P = P.get("predictions", P.get("items", list(P.values())))
    by = {str(p.get("rel_path")): p for p in P}
    rows = [json.loads(l) for l in open(f"{roles}/{role}.jsonl")]
    caps, leak, E, N, z = [], [], 0, 0, 0
    for r in rows:
        h = by[str(r["rel_path"])]["prediction"] if str(r["rel_path"]) in by else ""
        R = norm(r["raw_sentence"]).split(); e = ed(R, norm(h).split()); E += e; N += len(R)
        w = e / max(1, len(R)); caps.append(min(1, w)); z += w == 0
        if r["template_text"] != r["raw_sentence"]:
            leak.append(wer(r["template_text"], h) < w)
    print(role, dict(n=len(rows), pooled_wer=round(100 * E / N, 2), capmean=round(sum(caps) / len(caps), 3),
                     wer0=round(z / len(rows), 3), leak=round(sum(leak) / len(leak), 3) if leak else None))

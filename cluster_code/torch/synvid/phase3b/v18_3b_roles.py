"""Phase 3b v1.8 (descriptive): manifest + role rows for the three arm outputs. Cluster only."""
import json, sys
SV = "/scratch/pa2753/synvid"; V = f"{SV}/phase3b/v18"
man = open(f"{V}/manifest.jsonl", "w")
for arm in ("rate_a", "rate_b", "own"):
    with open(f"{V}/roles/p3b_{arm}.jsonl", "w") as f:
        for l in open(f"{SV}/phase3b/{arm}/rows.jsonl"):
            p = json.loads(l); i = f"{arm}__{p['pid']}"
            man.write(json.dumps(dict(id=i, video=f"{SV}/phase3b/{arm}/gen/{p['pid']}.mp4")) + "\n")
            f.write(json.dumps(dict(video_path=f"{V}/crops/{i}.npz", rel_path=i, raw_sentence=p["text"], transcript=p["text"],
                                    id=i, template_text=p["template_text"], pingpong=p["pingpong"])) + "\n")

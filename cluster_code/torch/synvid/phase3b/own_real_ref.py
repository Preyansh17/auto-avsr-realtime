"""Huge judge on the real s3_train clips of the templates used in the 3b own arm (descriptive reference)."""
import json, numpy as np
SV = "/scratch/pa2753/synvid"
rows = [json.loads(l) for l in open(f"{SV}/phase3b/own/rows.jsonl")]
J = {}
for l in open(f"{SV}/p1/judge_huge_s3_train.jsonl"):
    r = json.loads(l); J[r["take_id"]] = r
m = [J[r["template_tid"]] for r in rows if r["template_tid"] in J]
print(dict(n=len(m), capmean=round(float(np.mean([x["wer_cap1"] for x in m])), 3), wer0=round(float(np.mean([x["wer"] == 0 for x in m])), 3)))

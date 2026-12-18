"""t2m step 1b, v1.8 descriptive judge: role rows (mp4 crops, standard loader). Cluster only."""
import json, os
SV = "/scratch/pa2753/synvid"; T = f"{SV}/t2m/step1b"; V = f"{T}/v18"
R = "/scratch/th3482/Dysarthric_ASR/data/patients/splits/LATEST_combined/roles"
os.makedirs(f"{V}/roles", exist_ok=True)
tx = {}
for role in ("s3_train", "s3ov_train"):
    for l in open(f"{R}/{role}.jsonl"):
        if l.strip():
            x = json.loads(l); tx[x.get("take_id", x["video_path"].split("/")[-1][:-4])] = x["transcript"]
roles = {"t2m_a_real": [(f"a_{t}", f"{SV}/p1/crop240/crops/{t}.mp4", tx[t]) for t in open(f"{T}/heldout.txt").read().split()],
         "t2m_c_real": [(f"c_{t}", f"{T}/ov/crop/crops/{t}.mp4", tx[t]) for t in open(f"{T}/heldout_s3ov.txt").read().split()]}
for n in ("a", "b", "c"):
    roles[f"t2m_{n}"] = [(r["sid"], r["path"], r["text"]) for r in map(json.loads, open(f"{T}/{n}/rows.jsonl")) if r.get("path")]
for k, v in roles.items():
    with open(f"{V}/roles/{k}.jsonl", "w") as f:
        for i, p, t in v:
            f.write(json.dumps(dict(video_path=p, rel_path=i, raw_sentence=t, transcript=t, id=i)) + "\n")
    print(k, len(v))

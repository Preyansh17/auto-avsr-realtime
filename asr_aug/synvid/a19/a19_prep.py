"""A19: offline-set eval clips for the A18 arms. `manifest` writes the devcrop manifest; `roles` writes role files for clips
that got a crop. CPU only; reads Tianyu's split / raw videos read-only; writes /scratch/pa2753/synvid/a19/."""
import json, os, sys
sys.path.insert(0, "/scratch/pa2753/synvid/t2m2/code") if os.path.isdir("/scratch/pa2753/synvid/t2m2/code") else None
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../t2m2")
import pool  # noqa: E402  (raw_index, source_video, normalize, LC)
OUT = "/scratch/pa2753/synvid/a19"
SETS = {"s3_oov": "s3", "s3_test": "s3", "s3ov_test": "s3ov"}  # role -> domain
mode = sys.argv[1]
rows = {r: [json.loads(l) for l in open(f"{pool.LC}/{r}.jsonl") if l.strip()] for r in SETS}
if mode == "manifest":
    idx = pool.raw_index(); man = []; rep = {}
    for role, d in SETS.items():
        ok = bad = 0
        for x in rows[role]:
            v, nc = pool.source_video(d, x, idx)
            if v is None: bad += 1; continue
            man.append(dict(id=f"{d}__{x['take_id']}", video=v)); ok += 1
        rep[role] = dict(listed=len(rows[role]), with_unique_video=ok, dropped=bad)
    os.makedirs(OUT, exist_ok=True)
    open(f"{OUT}/devcrop_manifest.jsonl", "w").write("".join(json.dumps(m) + "\n" for m in man))
    json.dump(rep, open(f"{OUT}/manifest_report.json", "w"), indent=1); print(rep)
else:
    os.makedirs(f"{OUT}/split/roles", exist_ok=True); rep = {}
    for role, d in SETS.items():
        out = []
        for x in rows[role]:
            i = f"{d}__{x['take_id']}"; npz = f"{OUT}/crops/npz/{i}.npz"
            if not os.path.exists(npz): continue
            out.append(dict(id=i, take_id=i, rel_path=f"{i}.npz", domain=d, raw_sentence=x["raw_sentence"],
                            transcript=x["transcript"], norm=pool.normalize(x["transcript"]), video_path=npz))
        open(f"{OUT}/split/roles/a19_{role}.jsonl", "w").write("".join(json.dumps(o) + "\n" for o in out))
        rep[role] = dict(listed=len(rows[role]), with_crop=len(out), words=sum(len(o["norm"].split()) for o in out))
    json.dump(rep, open(f"{OUT}/roles_report.json", "w"), indent=1); print(rep)

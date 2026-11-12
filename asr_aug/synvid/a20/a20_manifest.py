"""A20: extra-train manifest for arm RS from the generated clips in a20/S (all must be valid)."""
import json
SV = "/scratch/pa2753/synvid"; O = f"{SV}/a20"
rows = [json.loads(l) for l in open(f"{O}/S/rows.jsonl") if l.strip()]
bad = [g["sid"] for g in rows if not g["valid"]]
assert not bad, bad
out = [dict(id=g["sid"], take_id=g["sid"], rel_path=g["sid"] + ".npz", domain="gen_dd", raw_sentence=g["transcript"],
            transcript=g["transcript"], norm=g["transcript"], video_path=g["npz_path"]) for g in rows]
open(f"{O}/a20_S.jsonl", "w").write("".join(json.dumps(o) + "\n" for o in out)); print(len(out), "clips")

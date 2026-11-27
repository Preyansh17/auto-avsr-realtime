"""A21: extra-train manifest from a gen.py sample dir. Usage: a21_manifest.py <sample_dir> <out.jsonl> <domain>"""
import json, sys
src, out, dom = sys.argv[1:4]
rows = [json.loads(l) for l in open(f"{src}/rows.jsonl") if l.strip()]
bad = [g["sid"] for g in rows if not g["valid"]]
assert not bad, bad
o = [dict(id=g["sid"], take_id=g["sid"], rel_path=g["sid"] + ".npz", domain=dom, raw_sentence=g["transcript"],
          transcript=g["transcript"], norm=g["transcript"], video_path=g["npz_path"]) for g in rows]
open(out, "w").write("".join(json.dumps(x) + "\n" for x in o)); print(len(o), "clips ->", out)

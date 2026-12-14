"""PLAN 8.2.1 arm C items (any python3, seconds): 240 C2 items with the C4 prompt, written before any generation.
rng = random.Random(20261213); per C2 chunk in order F1 c00..c11, F2 c00..c11: rng.sample(sorted sids, 10). Each item keeps its
C2 sentence, length rule and home first frame; prompt from a22/x/items_0_c<k> (same sid, C4 template); sid -> F<f>_<sid>.
Out: a32/gen/items_home_c0..c3/{items.jsonl, prep.json} (60 each, in selection order), a32/gen/items_home_map.jsonl."""
import json, random, shutil
from pathlib import Path

SV = Path("/scratch/pa2753/synvid"); OUT = SV / "a32/gen"; OUT.mkdir(parents=True, exist_ok=True)
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
V7 = "speaking clearly with large, clearly visible mouth movements, articulating every word"
C4 = "speaking clearly at a calm, natural pace"
rng = random.Random(20261213); sel = []
for f in (1, 2):
    for k in range(12):
        c = f"c{k:02d}"; items = {r["sid"]: r for r in jl(SV / f"a27/x/items_F{f}_{c}/items.jsonl")}
        base = {r["sid"]: r for r in jl(SV / f"a22/x/items_0_{c}/items.jsonl")}
        for sid in rng.sample(sorted(items), 10):
            r = dict(items[sid]); b = base[sid]
            assert b["text"] == r["text"] and V7 in r["prompt"] and r["prompt"].replace(V7, C4) == b["prompt"], (f, c, sid)
            r.update(sid=f"F{f}_{sid}", prompt=b["prompt"], src_gen=f"gen_F{f}_{c}", src_sid=sid); sel.append(r)
assert len(sel) == 240 and len({r["sid"] for r in sel}) == 240
for j in range(4):
    d = OUT / f"items_home_c{j}"; d.mkdir(exist_ok=True)
    (d / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in sel[60 * j:60 * (j + 1)]))
    shutil.copy(SV / f"a27/x/items_F{1 if j < 2 else 2}_c00/prep.json", d / "prep.json")
(OUT / "items_home_map.jsonl").write_text("".join(json.dumps(dict(sid=r["sid"], src_gen=r["src_gen"], src_sid=r["src_sid"],
                                                                   fold=r["fold"], template=r["template"])) + "\n" for r in sel))
print("arm C items", len(sel), "sentences", len({r["text"] for r in sel}), "templates", len({r["template"] for r in sel}))

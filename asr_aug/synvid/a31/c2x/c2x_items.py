"""PLAN 7.31.6 C2X step 3 (copy of a27/c2_items.py; FR a31/c2x/frames, OUT a31/c2x/x; same items, seeds and assignment rule). Original: PLAN 7.27 C2 step 3 (any python3): gate items for the two in-home-frame corpora. For fold f in (1, 2): the same 1,200
V7 items as x1200_v7 (a22/x/items_0_c00_v7 .. c11_v7: same sentences, prompts (artic), lengths, sids), with only the first
frame changed to a QA-kept R-rule frame of fold f. Assignment as the MacBook corpus (round-robin over a shuffled frame list):
Random(20261204 + f).shuffle(kept frames of fold f, sorted by take_id); item at global position j (0..1199, chunk order) gets
frame order[j % n_f]. Writes a27/x/items_F<f>_c00..c11/{items.jsonl, prep.json} and a27/x/items_prep.json (counts only).
usage: c2_items.py"""
import json, random
from collections import Counter
from pathlib import Path

SV = Path("/scratch/pa2753/synvid"); FR = SV / "a31/c2x/frames"; X = SV / "a22/x"; OUT = SV / "a31/c2x/x"
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
frames = {r["take_id"]: r for r in jl(FR / "frames.jsonl") if "png" in r}
keep = {q["take_id"] for q in jl(FR / "qa.jsonl") if q["keep"]}
rep = dict(seed_base=20261204, folds={})
for f in (1, 2):
    pool = sorted(t for t in keep if frames[t]["fold"] == f); order = list(pool); random.Random(20261204 + f).shuffle(order)
    j = 0; use = Counter(); dates = Counter()
    for k in range(12):
        c = f"c{k:02d}"; base = X / f"items_0_{c}_v7"; items = jl(base / "items.jsonl"); prep = json.load(open(base / "prep.json"))
        assert len(items) == 100, (c, len(items)); out = []
        for it in items:
            fr = frames[order[j % len(order)]]; j += 1; use[fr["take_id"]] += 1; dates[fr["date"]] += 1
            r = dict(it); r.update(first_frame=fr["png"], template=f"home:{fr['take_id']}", template_date=fr["date"][-5:], fold=f,
                                   src_size=fr["src_size"], box=fr["box"], mouth_xy=fr["mouth_xy"], mouth_rel=fr["mouth_rel"],
                                   face_ratio=fr["face_ratio"])
            out.append(r)
        d = OUT / f"items_F{f}_{c}"; d.mkdir(parents=True, exist_ok=True)
        (d / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out))
        (d / "prep.json").write_text(json.dumps(dict(prep, c2_fold=f, first_frames=f"a31/c2x/frames/F{f} (R rule, x at TXF, QA kept)",
                                                     frame_seed=20261204 + f, n_frames=len(order)), indent=1) + "\n")
    assert j == 1200
    rep["folds"][f] = dict(frames=len(order), items=j, uses_min=min(use.values()), uses_max=max(use.values()),
                           items_per_date=dict(sorted(dates.items())))
(OUT / "items_prep.json").write_text(json.dumps(rep, indent=1) + "\n"); print(json.dumps(rep))

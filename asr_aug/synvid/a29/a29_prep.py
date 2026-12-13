#!/usr/bin/env python3
"""PLAN 7.29 step 0 (CPU): split root a29/split for the leave-one-day-out (LODO) and matched random-split (RCV) in-home folds.
  a29/split/roles/: symlinks to every a25/split/roles/*.jsonl (unchanged T0 roles + eval roles) plus training roles
    ih_L<k>.jsonl  LODO fold k: every a20_home row NOT recorded on day k (dates from Tianyu's dc_home_all `date`, joined on take_id)
    ih_R<k>.jsonl  RCV fold k: a random hold-out of exactly the size of day k (random.Random(20261229) shuffle, folds filled in
                   day order), training = the other 6 RCV folds. Same training size per fold as LODO by construction (before guard).
  Text guard (as HW2): a training row whose normalised text (`norm`) equals any held-out clip's text is dropped from that fold.
  a29/folds.json: clip key -> {day, L, R}; a29/prep.json: counts only.
usage: latentsync python a29_prep.py"""
import json, os, random
from collections import Counter
from pathlib import Path

SV = Path("/scratch/pa2753/synvid"); A = SV / "a25/split/roles"; O = SV / "a29"; R = O / "split/roles"
MAN = Path("/scratch/th3482/Dysarthric_ASR/data/patients/splits/semg3_rcv_20261109_v1/roles/dc_home_all.jsonl")
key = lambda r: r["rel_path"].split("/")[-1].removesuffix(".npz")
rows = [json.loads(l) for l in open(A / "a20_home.jsonl") if l.strip()]; assert len(rows) == 193
date = {json.loads(l)["take_id"]: json.loads(l)["date"] for l in open(MAN) if l.strip()}
day = {key(r): date[r["take_id"]] for r in rows}; assert len(day) == 193
DAYS = sorted(set(day.values())); size = Counter(day.values())
assert [size[d] for d in DAYS] == [47, 21, 62, 15, 24, 14, 10], [size[d] for d in DAYS]
ids = sorted(day); rng = random.Random(20261229); sh = ids[:]; rng.shuffle(sh)
rfold, i = {}, 0
for k, d in enumerate(DAYS):
    for c in sh[i:i + size[d]]: rfold[c] = k
    i += size[d]
lfold = {c: DAYS.index(day[c]) for c in ids}
R.mkdir(parents=True, exist_ok=True)
for f in sorted(A.glob("*.jsonl")):
    dst = R / f.name
    if not os.path.lexists(dst): os.symlink(f, dst)
rep = dict(days={d: size[d] for d in DAYS}, rcv_seed=20261229, folds={})
for tag, fold in (("L", lfold), ("R", rfold)):
    for k in range(7):
        held = {c for c in ids if fold[c] == k}; ht = {r["norm"] for r in rows if key(r) in held}
        tr = [r for r in rows if key(r) not in held]; kept = [r for r in tr if r["norm"] not in ht]
        (R / f"ih_{tag}{k}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in kept))
        rep["folds"][f"{tag}{k}"] = dict(held=len(held), held_days=dict(Counter(day[c] for c in held)), train=len(kept),
                                         guard_dropped=len(tr) - len(kept), train_days=len({day[key(r)] for r in kept}))
    assert sum(1 for c in ids if fold[c] is not None) == 193 and sorted(Counter(fold.values()).values()) == sorted(size.values())
rep["rcv_folds_mixing_days"] = {f"R{k}": len({day[c] for c in ids if rfold[c] == k}) for k in range(7)}
(O / "folds.json").write_text(json.dumps({c: dict(day=day[c], L=lfold[c], R=rfold[c]) for c in ids}, indent=0))
(O / "prep.json").write_text(json.dumps(rep, indent=1) + "\n"); print(json.dumps(rep, indent=1))

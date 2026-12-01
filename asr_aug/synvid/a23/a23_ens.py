#!/usr/bin/env python3
"""PLAN 7.23.8 T7: build usr2_eval-format predictions per ensemble from a23_ensdec.py raw files (CPU, counts only on stdout).
Ensemble S (member indices): candidates = union entries produced by at least one member of S; score = mean over members of S
of the forced score; sorted descending (stable), first KEEP kept as nbest / nbest_scores; top-1 = prediction.
Member check (pre-registered): each member alone (its own candidates ranked by its own beam h.score) must give the same
normalised top-1 as its stored predictions on >= MIN_MATCH of the clips (rebuilt checkpoint = the evaluated one); exit 4 if not.
usage: a23_ens.py --run-dir OUT --roles r1 ... --ens e5=0,1,2,3,4 e2a=1,2 e2b=3,4 --member-preds stock=DIR T0t=DIR ...
writes OUT/<ens>/evaluation/<role>.predictions.json and OUT/member_check.json."""
import argparse
import json
from pathlib import Path

KEEP = 40
MIN_MATCH = 445 / 448


def edits(r, h):  # = a23_decode.edits (S, D, I of a Levenshtein alignment)
    n, m = len(r), len(h); D = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1): D[i][0] = i
    for j in range(m + 1): D[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i][j] = min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + (r[i - 1] != h[j - 1]))
    i, j, s, d, ins = n, m, 0, 0, 0
    while i or j:
        if i and j and D[i][j] == D[i - 1][j - 1] + (r[i - 1] != h[j - 1]):
            s += r[i - 1] != h[j - 1]; i -= 1; j -= 1
        elif i and D[i][j] == D[i - 1][j] + 1:
            d += 1; i -= 1
        else:
            ins += 1; j -= 1
    return s, d, ins


ap = argparse.ArgumentParser()
ap.add_argument("--run-dir", type=Path, required=True)
ap.add_argument("--roles", nargs="+", required=True)
ap.add_argument("--ens", nargs="+", required=True, help="name=i,j,... (member indices)")
ap.add_argument("--member-preds", nargs="*", default=[], help="name=evaluation dir of that member's stored predictions")
a = ap.parse_args()
summ = json.loads((a.run_dir / "summary.json").read_text()); names = summ["members"]
ens = {e.split("=")[0]: [int(i) for i in e.split("=")[1].split(",")] for e in a.ens}
for e, S in ens.items():
    assert S and all(0 <= i < len(names) for i in S) and len(set(S)) == len(S), (e, S)
    print(f"ensemble {e}: {[names[i] for i in S]}", flush=True)
mp = dict(x.split("=", 1) for x in a.member_preds)
chk = {n: dict(match=0, clips=0) for n in mp}
tot = {e: dict(edits=0, words=0) for e in ens}
for role in a.roles:
    raw = json.loads((a.run_dir / "raw" / f"{role}.json").read_text())
    for e, S in ens.items():
        out = []
        for x in raw:
            cs = [c for c in x["cands"] if set(c["src"]) & set(S)]
            sc = [sum(c["scores"][i] for i in S) / len(S) for c in cs]
            order = sorted(range(len(cs)), key=lambda j: -sc[j])[:KEEP]
            top = cs[order[0]]; ref = x["normalized_ground_truth"].split(); hyp = top["norm"].split()
            s, d, i = edits(ref, hyp)
            out.append(dict(rel_path=x["rel_path"], position=x.get("position"), ground_truth=x["ground_truth"], prediction=top["text"],
                            normalized_ground_truth=x["normalized_ground_truth"], normalized_prediction=top["norm"],
                            edit_distance=s + d + i, reference_words=len(ref), substitutions=s, deletions=d, insertions=i,
                            nbest=[cs[j]["text"] for j in order], nbest_scores=[round(sc[j], 4) for j in order],
                            frames=x["frames"], members=[names[k] for k in S], n_union=len(cs)))
        dst = a.run_dir / e / "evaluation"; dst.mkdir(parents=True, exist_ok=True)
        (dst / f"{role}.predictions.json").write_text(json.dumps(out, indent=1))
        ed, w = sum(y["edit_distance"] for y in out), sum(y["reference_words"] for y in out)
        tot[e]["edits"] += ed; tot[e]["words"] += w
        print(f"{e} {role} clips {len(out)} plain errors {ed} / {w}", flush=True)
    for n, dr in mp.items():
        k = names.index(n); stored = {y["rel_path"]: y["normalized_prediction"] for y in json.loads((Path(dr) / f"{role}.predictions.json").read_text())}
        for x in raw:
            own = [c for c in x["cands"] if str(k) in c["own"]]
            best = max(own, key=lambda c: c["own"][str(k)])["norm"]
            chk[n]["clips"] += 1; chk[n]["match"] += int(stored.get(x["rel_path"]) == best)
bad = {n: v for n, v in chk.items() if v["clips"] and v["match"] / v["clips"] < MIN_MATCH}
for n, v in chk.items():
    print(f"member check {n}: own top-1 = stored top-1 on {v['match']} / {v['clips']}", flush=True)
(a.run_dir / "member_check.json").write_text(json.dumps(dict(check=chk, failed=list(bad), totals=tot), indent=1) + "\n")
if bad:
    raise SystemExit(f"MEMBER CHECK FAILED {sorted(bad)} (rebuilt checkpoint differs from the evaluated soup?)")
print("A23 ENS DONE", flush=True)

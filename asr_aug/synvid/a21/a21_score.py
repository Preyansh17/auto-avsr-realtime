"""A21 scorer: arm - R on the in-home clips and three offline sets, paired clip bootstrap. Reading frozen in README A21.
Usage: a21_score.py ARM [ARM ...] [--seeds 1-5]. R = A20 arm R (a20/runs/R), arms = a21/runs/<ARM>."""
import json, random, sys
from pathlib import Path
SV = Path("/scratch/pa2753/synvid"); O = SV / "a21"; DRAWS = 4000
args = sys.argv[1:]; lo_s, hi_s = 1, 5
if "--seeds" in args:
    i = args.index("--seeds"); lo_s, hi_s = map(int, args[i + 1].split("-")); del args[i:i + 2]
SEEDS = [str(s) for s in range(lo_s, hi_s + 1)]
import os
# A21_RUNS=runs2: the retrain for the extra test set (README A21 "Retrain for v34"); R is then read from runs2/R, not A20.
RUNS = os.environ.get("A21_RUNS", "runs")
ROLES = ("a20_home", "a19_s3_oov", "a19_s3ov_test", "a19_s3_test") + (("a21_v34_test",) if RUNS != "runs" else ())
rdir = lambda arm, s: (SV / "a20/runs/R" if arm == "R" and int(s) <= 5 and RUNS == "runs" else O / RUNS / arm) / f"seed{s}"
def load(arm, s, alpha, role):
    d = json.loads((rdir(arm, s) / f"a{alpha}/evaluation/{role}.predictions.json").read_text())
    return {r["rel_path"]: (r["edit_distance"], len(r["normalized_ground_truth"].split())) for r in d}
out = {}
for arm in args:
    res = {}
    for alpha in ("0.75", "1.0"):
        rep = {}
        for role in ROLES:
            per = {(a, s): load(a, s, alpha, role) for a in ("R", arm) for s in SEEDS}
            clips = sorted(per["R", SEEDS[0]]); assert all(sorted(v) == clips for v in per.values())
            tot = {a: sum(per[a, s][c][0] for s in SEEDS for c in clips) for a in ("R", arm)}
            diff = [sum(per[arm, s][c][0] - per["R", s][c][0] for s in SEEDS) for c in clips]
            rng = random.Random(20261203); b = sorted(sum(diff[rng.randrange(len(clips))] for _ in clips) for _ in range(DRAWS))
            lo, hi = b[int(0.025 * DRAWS)], b[int(0.975 * DRAWS) - 1]; d = sum(diff)
            rep[role] = dict(clips=len(clips), words=sum(per["R", SEEDS[0]][c][1] for c in clips), errors=tot,
                             per_seed={f"{a}/{s}": sum(per[a, s][c][0] for c in clips) for a in ("R", arm) for s in SEEDS},
                             diff=d, ci95=[lo, hi], ci_upper_lt0=bool(hi < 0),
                             reading="promising" if d <= -5 * len(SEEDS) else "harm" if lo > 0 else "no change")
        res[alpha] = rep
    out[arm] = res
    h = res["0.75"]["a20_home"]; print(arm, "in-home", h["errors"], "diff", h["diff"], h["ci95"], h["reading"])
tag = "_".join(args) + ("" if (lo_s, hi_s) == (1, 5) else f"_s{lo_s}-{hi_s}")
(O / (f"score_{tag}.json" if RUNS == "runs" else f"score_{RUNS}_{tag}.json")).write_text(json.dumps(out, indent=1) + "\n"); print(json.dumps(out, indent=1))

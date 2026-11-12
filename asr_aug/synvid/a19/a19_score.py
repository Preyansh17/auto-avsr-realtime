"""A19 scorer: per offline set, word errors of A0/A1/A3x1/A3x5 (seeds 4-6), paired clip bootstrap. Reading frozen in README A19."""
import json, random, sys
from pathlib import Path
sys.path.insert(0, "/scratch/pa2753/synvid/v0/code")
from v0_score import ref_errors
V = Path("/scratch/pa2753/synvid/v0"); SEEDS = ["4", "5", "6"]; ARMS = ("A0", "A1", "A3x1", "A3x5"); DRAWS = 4000
SETS = ("a19_s3_oov", "a19_s3ov_test", "a19_s3_test")
W = set(V.joinpath("split/W.txt").read_text().split())
def run_dir(arm, s): return V / ("runs" if arm in ("A0", "A1") else "runs_a19") / arm / f"seed{s}"
def load(arm, s, alpha, role):
    return json.loads((run_dir(arm, s) / f"a19_a{alpha}/evaluation/{role}.predictions.json").read_text())
out = {}
for alpha in ("0.75", "1.0"):
    rep = {}
    # reproduction check on v0_T (W-token errors, as A14/A18)
    wt = {}
    for arm in ARMS:
        wt[arm] = sum(sum(x and y for x, y in zip(ref_errors(r["normalized_ground_truth"].split(), r["normalized_prediction"].split()),
                         [w in W for w in r["normalized_ground_truth"].split()]))
                      for s in SEEDS for r in load(arm, s, alpha, "v0_T"))
    rep["v0_T_W_errors"] = wt
    for role in SETS:
        per = {}
        for arm in ARMS:
            for s in SEEDS:
                per[arm, s] = {r["rel_path"]: (r["edit_distance"], len(r["normalized_ground_truth"].split())) for r in load(arm, s, alpha, role)}
        clips = sorted(per["A0", "4"]); assert all(sorted(v) == clips for v in per.values())
        tot = {arm: sum(per[arm, s][c][0] for s in SEEDS for c in clips) for arm in ARMS}
        words = sum(per["A0", s][c][1] for s in SEEDS for c in clips)
        def boot(x, y):
            diff = [sum(per[x, s][c][0] - per[y, s][c][0] for s in SEEDS) for c in clips]
            rng = random.Random(20261119); b = sorted(sum(diff[rng.randrange(len(clips))] for _ in clips) for _ in range(DRAWS))
            lo, hi = b[int(0.025 * DRAWS)], b[int(0.975 * DRAWS) - 1]
            return dict(diff=sum(diff), ci95=[lo, hi], reading="gain" if hi < 0 else "harm" if lo > 0 else "no detectable change")
        rep[role] = dict(clips=len(clips), words_x_seeds=words, errors=tot, by_seed={f"{a}/{s}": sum(per[a, s][c][0] for c in clips) for a in ARMS for s in SEEDS},
                         wer_pct={a: round(100 * tot[a] / words, 2) for a in ARMS},
                         contrasts={f"{x}-{y}": boot(x, y) for x, y in (("A3x1", "A0"), ("A3x5", "A0"), ("A1", "A0"))})
    out[alpha] = rep
print(json.dumps(out, indent=1)); (V.parent / "a19").mkdir(exist_ok=True); (V.parent / "a19" / "score.json").write_text(json.dumps(out, indent=1) + "\n")

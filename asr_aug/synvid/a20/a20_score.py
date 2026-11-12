"""A20 scorer: RS - R on the in-home clips and three offline sets, seeds 1-5, paired clip bootstrap. Reading frozen in README A20."""
import json, random
from pathlib import Path
O = Path("/scratch/pa2753/synvid/a20"); SEEDS = [str(s) for s in range(1, 6)]; ARMS = ("R", "RS"); DRAWS = 4000
ROLES = ("a20_home", "a19_s3_oov", "a19_s3ov_test", "a19_s3_test")
out = {}
for alpha in ("0.75", "1.0"):
    rep = {}
    for role in ROLES:
        per = {}
        for arm in ARMS:
            for s in SEEDS:
                d = json.loads((O / f"runs/{arm}/seed{s}/a{alpha}/evaluation/{role}.predictions.json").read_text())
                per[arm, s] = {r["rel_path"]: (r["edit_distance"], len(r["normalized_ground_truth"].split())) for r in d}
        clips = sorted(per["R", "1"]); assert all(sorted(v) == clips for v in per.values())
        tot = {a: sum(per[a, s][c][0] for s in SEEDS for c in clips) for a in ARMS}
        words = sum(per["R", s][c][1] for s in SEEDS for c in clips)
        diff = [sum(per["RS", s][c][0] - per["R", s][c][0] for s in SEEDS) for c in clips]
        rng = random.Random(20261121); b = sorted(sum(diff[rng.randrange(len(clips))] for _ in clips) for _ in range(DRAWS))
        lo, hi = b[int(0.025 * DRAWS)], b[int(0.975 * DRAWS) - 1]
        rep[role] = dict(clips=len(clips), words=words // len(SEEDS), errors=tot,
                         per_seed={f"{a}/{s}": sum(per[a, s][c][0] for c in clips) for a in ARMS for s in SEEDS},
                         mean_errors_per_model={a: round(tot[a] / len(SEEDS), 1) for a in ARMS},
                         diff=sum(diff), ci95=[lo, hi], reading="gain" if hi < 0 else "harm" if lo > 0 else "no detectable change")
    out[alpha] = rep
h = out["0.75"]["a20_home"]["mean_errors_per_model"]["R"]
out["reproduction_check"] = dict(R_mean_in_home_errors=h, reference_F1_plain=112, ok=abs(h - 112) <= 15)
print(json.dumps(out, indent=1)); (O / "score.json").write_text(json.dumps(out, indent=1) + "\n")

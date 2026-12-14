"""PLAN 7.26 readout for base B (T0 + 296 v3.4 rows): reads one a23_chain.py fp32 run (names stock, T0t, T0tR2 = T0 ref;
TRall = BR1; TRallR2 = BR2; TRallx4 = BX4, when present). ref = per-clip mean of the three T0 soups (plain, chain). Paired
clip bootstrap 10k, RandomState(0) (as a23_pool). Offline rule uses the 198 read clips WITHOUT test57 (a21_v34_test, same
session as trall).
B0 (BR1 only): descriptive (7.26a: the B_x2 condition is dropped; TRall plain 116 > 114 decided it before B0).
BX4 (7.26a): 7.24.0 screen rule, chain <= ref - 8 AND CI upper < 0 -> replicate (seeds 2/4/5/6) and confirm by the 7.24.0
confirm rule; harm = CI lower > 0; x4 - TRall (seed-matched, paired) descriptive.
Headline (BR1 + BR2): pooled chain <= -16 and CI upper < 0, BR2 <= ref - 5, mean plain <= ref plain, each B offline-198
plain <= worst T0 offline-198. Harm = pooled CI lower > 0. Counts only.
usage: b_read.py --chain a23/score/<tag>.json"""
import argparse, json
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("--chain", required=True); ap.add_argument("--boot", type=int, default=10000)
a = ap.parse_args(); C = json.load(open(a.chain)); pc, F = C["per_clip"], C["files"]
T0 = ["stock", "T0t", "T0tR2"]; B = [n for n in ("TRall", "TRallR2") if n in pc]; X = [n for n in ("TRallx4",) if n in pc]
assert all(n in pc for n in T0) and "TRall" in pc, sorted(pc)
clips = sorted(pc["stock"]); assert len(clips) == 193 and all(set(pc[n]) == set(clips) for n in T0 + B + X)
OFF198 = ["a19_s3_oov", "a19_s3_test", "a19_s3ov_test", "t_val65"]


def v(n, j): return np.array([pc[n][c][j] for c in clips], float)


ref = {j: np.mean([v(n, j) for n in T0], 0) for j in (0, 1)}


def boot(d):
    s = d[np.random.RandomState(0).randint(0, len(d), (a.boot, len(d)))].sum(1)
    return dict(point=round(float(d.sum()), 2), ci=[round(float(np.percentile(s, 2.5)), 2), round(float(np.percentile(s, 97.5)), 2)])


def off(n):
    pr = F[n]["offline"]["per_role_plain"]; return dict(off198=int(sum(pr[r] for r in OFF198)), test57_plain=int(pr["a21_v34_test"]),
                                                      offline255_plain=int(F[n]["offline"]["plain"]["err"]))


R = dict(chain=a.chain, ref=dict(plain=round(float(ref[0].sum()), 2), chain=round(float(ref[1].sum()), 2)),
         systems={n: dict(plain=int(F[n]["plain"]["err"]), chain=int(F[n]["chain"]["err"]), **off(n)) for n in T0 + B + X})
for n in B + X:
    R["systems"][n].update(vs_ref_plain=boot(v(n, 0) - ref[0]), vs_ref_chain=boot(v(n, 1) - ref[1]))
t = R["systems"]["TRall"]; R["B_x2_dropped"] = dict(trall_chain=t["chain"], trall_plain=t["plain"], note="7.26a: condition plain <= 114 unreachable (plain 116 is the soup's own decode); BX4 replaces it")
if "TRallx4" in X:
    x = R["systems"]["TRallx4"]; c = x["vs_ref_chain"]
    R["x4"] = dict(vs_TRall_chain=boot(v("TRallx4", 1) - v("TRall", 1)), vs_TRall_plain=boot(v("TRallx4", 0) - v("TRall", 0)),
                   screen_pass=bool(c["point"] <= -8 and c["ci"][1] < 0), harm=bool(c["ci"][0] > 0),
                   off198_le_worst_T0=bool(x["off198"] <= max(R["systems"][n]["off198"] for n in T0)))
if "TRallR2" in B:
    pooled = boot(sum(v(n, 1) - ref[1] for n in B)); pooled_plain = boot(sum(v(n, 0) - ref[0] for n in B))
    worst = max(R["systems"][n]["off198"] for n in T0)
    parts = dict(pooled_le_m16_ci=bool(pooled["point"] <= -16 and pooled["ci"][1] < 0),
                 br2_le_ref_m5=bool(R["systems"]["TRallR2"]["vs_ref_chain"]["point"] <= -5),
                 mean_plain_le_ref=bool(np.mean([R["systems"][n]["plain"] for n in B]) <= ref[0].sum()),
                 offline198_le_worst_T0=bool(all(R["systems"][n]["off198"] <= worst for n in B)))
    R["headline"] = dict(pooled_chain=pooled, pooled_plain=pooled_plain, worst_T0_off198=worst, parts=parts,
                         label="v3.4 clips help in-home" if all(parts.values()) else "harm" if pooled["ci"][0] > 0 else "no change")
out = Path(a.chain).with_name(Path(a.chain).stem + "_b.json"); out.write_text(json.dumps(R, indent=1) + "\n")
print(json.dumps(R, indent=1))

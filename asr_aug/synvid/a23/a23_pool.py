"""PLAN 7.23.6 R2 rule: pooled two-pair paired clip bootstrap of in-home chain errors.
Each --pair is REPORT.json:ARM:CONTROL, where REPORT is an a23_chain.py output that holds per_clip for both tags. Per clip,
d = sum over pairs of (ARM chain - CONTROL chain); bootstrap 10k resamples of clips, seed 0 (same as a23_chain.boot).
T6 confirmed only if the LAST pair's diff <= 0 AND the pooled CI upper < 0. Counts only.
usage: a23_pool.py --pair r1.json:T6oof:T0t --pair r2.json:T6oofR2:T0tR2 [--metric chain|plain]"""
import argparse, json
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("--pair", action="append", required=True)
ap.add_argument("--metric", default="chain", choices=["plain", "chain"]); ap.add_argument("--boot", type=int, default=10000)
a = ap.parse_args(); m = 0 if a.metric == "plain" else 1
diffs = []
for p in a.pair:
    f, arm, ctl = p.rsplit(":", 2); pc = json.load(open(f))["per_clip"]
    A, C = pc[arm], pc[ctl]; assert set(A) == set(C), f"{p}: clip sets differ ({len(A)} vs {len(C)})"
    d = {k: A[k][m] - C[k][m] for k in A}; diffs.append(d)
    print(f"{p}: {a.metric} arm {sum(v[m] for v in A.values())} control {sum(v[m] for v in C.values())} diff {sum(d.values())} clips {len(d)}", flush=True)
keys = sorted(diffs[0]); assert all(set(d) == set(keys) for d in diffs), "pairs cover different clips"
x = np.array([sum(d[k] for d in diffs) for k in keys], float)
s = x[np.random.RandomState(0).randint(0, len(x), (a.boot, len(x)))].sum(1)
lo, hi = float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5)); last = sum(diffs[-1].values())
print(f"POOLED {a.metric} diff {int(x.sum())} 95% CI [{lo:.0f}, {hi:.0f}] over {len(x)} clips, {len(diffs)} pairs", flush=True)
print(f"R2 RULE {'PASS' if last <= 0 and hi < 0 else 'FAIL'}: last pair diff {last} (<= 0), pooled CI upper {hi:.0f} (< 0)", flush=True)

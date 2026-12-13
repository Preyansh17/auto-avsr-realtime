"""PLAN 7.31 item 4: how big and how significant is the T6 random-band (black out-of-frame wedge) augmentation effect?
Reads a23/score/final723.json (per-clip [plain, chain] errors, 193 in-home clips) + a23/cov/covariates.json (oof_frac, date).
Per contrast x metric x subset: total error diff, WER points, clips better/worse/tied, 95% paired clip bootstrap CI (10k, seed 0),
two-sided sign-flip permutation p (10k, seed 1). Counts only. usage: t6_sig.py FINAL723 COVARIATES OUT.json"""
import json, sys
import numpy as np

fin, cov_f, out = sys.argv[1:4]
pc = json.load(open(fin))["per_clip"]; cov = json.load(open(cov_f))
keys = sorted(pc["T0t"]); assert all(set(pc[m]) == set(keys) for m in pc)
oof = {k: cov[k]["oof_frac"] > 0.02 for k in keys}
words = {k: cov[k]["words"] for k in keys}
subsets = {"all_193": keys, "oof_gt2pct": [k for k in keys if oof[k]], "no_oof": [k for k in keys if not oof[k]]}
for dte in sorted({cov[k]["date"] for k in keys}):
    subsets[f"day_{dte}"] = [k for k in keys if cov[k]["date"] == dte]
contrasts = {  # name: list of (arm, control) pairs, per-clip diffs summed over pairs
    "R1 T6oof-T0t (seeds 1/3/7/42)": [("T6oof", "T0t")],
    "R2 T6oofR2-T0tR2 (seeds 2/4/5/6)": [("T6oofR2", "T0tR2")],
    "pooled R1+R2 (pre-registered test)": [("T6oof", "T0t"), ("T6oofR2", "T0tR2")],
    "8-seed soups T6oof8-T0t8 (descriptive)": [("T6oof8", "T0t8")],
    "NOISE REF: T0tR2-T0t (same recipe, two seed sets)": [("T0tR2", "T0t")],
    "NOISE REF: T0t-stock (same recipe, rerun)": [("T0t", "stock")],
}
B = 10000; res = {"n_clips": len(keys), "n_words": sum(words.values()), "subset_sizes": {}, "rows": []}
for sname, ks in subsets.items():
    res["subset_sizes"][sname] = {"clips": len(ks), "words": sum(words[k] for k in ks)}
for cname, pairs in contrasts.items():
    for mi, metric in enumerate(["plain", "chain"]):
        for sname, ks in subsets.items():
            x = np.array([sum(pc[a][k][mi] - pc[c][k][mi] for a, c in pairs) for k in ks], float)
            n = len(x); w = sum(words[k] for k in ks) * len(pairs)
            bs = x[np.random.RandomState(0).randint(0, n, (B, n))].sum(1)
            signs = np.random.RandomState(1).choice([-1.0, 1.0], (B, n))
            perm = (signs * x).sum(1); p = float((np.abs(perm) >= abs(x.sum()) - 1e-9).mean())
            res["rows"].append({"contrast": cname, "metric": metric, "subset": sname, "clips": n,
                "arm_err": int(sum(pc[a][k][mi] for a, _ in pairs for k in ks)),
                "ctl_err": int(sum(pc[c][k][mi] for _, c in pairs for k in ks)),
                "diff": int(x.sum()), "wer_pp": round(100 * x.sum() / w, 2),
                "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                "p_signflip": round(p, 4), "clips_worse": int((x > 0).sum()), "clips_better": int((x < 0).sum()),
                "clips_tied": int((x == 0).sum())})
json.dump(res, open(out, "w"), indent=1)
print("subset sizes", res["subset_sizes"])
for r in res["rows"]:
    if r["subset"] in ("all_193", "oof_gt2pct", "no_oof"):
        print(f'{r["contrast"][:48]:48s} {r["metric"]:5s} {r["subset"]:10s} n={r["clips"]:3d} {r["arm_err"]:4d}-{r["ctl_err"]:4d} '
              f'= {r["diff"]:+4d} ({r["wer_pp"]:+.2f} pp) CI [{r["ci95"][0]:+.0f}, {r["ci95"][1]:+.0f}] p={r["p_signflip"]:.3f} '
              f'worse/better/tied {r["clips_worse"]}/{r["clips_better"]}/{r["clips_tied"]}')

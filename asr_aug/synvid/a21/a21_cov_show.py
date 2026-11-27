"""A21 step 0: print the covariate table and check what the geometry fields mean (home vs pool)."""
import json
import numpy as np
SV = "/scratch/pa2753/synvid"
d = json.load(open(f"{SV}/a21/cov/report.json")); print("clips", d["clips"], "errors", d["errors"], "words", d["words"], "pool", d["pool_clips"])
print("| covariate | low tercile err/word | high tercile | ratio [95% CI] | matters | home median | pool median | shift (pool IQR) |\n|---|---|---|---|---|---|---|---|")
for k, v in d["covariates"].items():
    print(f"| {k} | {v['low_tercile_rate']:.3f} | {v['high_tercile_rate']:.3f} | {v['ratio']:.2f} {v['ci95']} | {v['matters']} | {v['home_median']} | {v['pool_median']} | {v['shift_in_pool_iqr']} |")
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
for name, rows in (("home", jl(f"{SV}/a20/split/roles/a20_home.jsonl")[:3]), ("pool", [jl(f"{SV}/a20/split/roles/a20_R_train.jsonl")[i] for i in (0, 300, -1)])):
    for x in rows:
        z = np.load(x["video_path"], allow_pickle=True)
        print(name, x.get("domain"), "wh", int(z["width"]), int(z["height"]), "center0", z["center"][0].round(1).tolist(), "matrix0", z["matrix"][0].round(3).tolist(), "frames", len(z["pts"]), "fps~", round(float(1 / np.median(np.diff(z["pts"]))), 1) if len(z["pts"]) > 2 else None)
rows = jl(f"{SV}/a21/cov/clips.jsonl")
A = {k: np.array([r[k] for r in rows]) for k in rows[0] if k != "id"}
print("centre_off quantiles", np.percentile(A["centre_off"], [0, 10, 33, 50, 67, 90, 100]).round(3).tolist())
for a, b in (("centre_off", "brightness"), ("centre_off", "scale"), ("brightness", "contrast"), ("scale", "brightness")):
    print("corr", a, b, round(float(np.corrcoef(A[a], A[b])[0, 1]), 3))

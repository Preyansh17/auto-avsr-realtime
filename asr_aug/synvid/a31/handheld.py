"""PLAN 7.31.3 H0: recording-condition gap between in-home handheld clips, the training sources and the synthetic pools. CPU, usr2 env.
From each clip's devcrop npz (points = 28 tracked mouth-region landmarks in source pixels, 8 / 14 = mouth corners, 11 / 17 = lip
midline top / bottom; missing = no face), frames with a face only, per clip:
  jitter / jit90  median / 90th pct frame-to-frame step of the mouth centre, in mouth widths   -> camera shake (+ head motion)
  drift           SD of the 0.5 s moving-average mouth centre, in mouth widths              -> slow handheld wander
  roll_sd / roll  SD / median |angle| of the mouth line (deg)                              -> in-plane tilt changes / mean tilt
  yaw             median (|top-left corner| - |top-right corner|) / mouth width              -> left-right turn (sign = side)
  pitch           median lip height at rest proxy: |11-17| p10 / mouth width                -> vertical view-angle proxy (closed-lip foreshortening)
  mouth_frac      median mouth width / short side of the source frame                       -> mouth scale in the camera frame
  mouth_px        median mouth width in source pixels                                       -> resolution on the mouth
Groups: MacBook s3 / s3ov train, iPhone real-conversation train, in-home (a20_home, 193 test clips: aggregate condition statistics
only, by day), synthetic V7 MacBook-frame pool (x1200_v7), synthetic C2 in-home-frame pools (x1200_v7h1 / h2).
Output a31/handheld/summary.md + handheld.json (per-group medians and p10 / p90; no per-clip patient data leaves Torch)."""
import json, os
import numpy as np

SV = "/scratch/pa2753/synvid"; O = f"{SV}/a31/handheld"; os.makedirs(O, exist_ok=True)
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
R = f"{SV}/a29/split/roles"
GROUPS = {"MacBook s3 train": [f"{R}/t_s3_train.jsonl"], "MacBook s3ov train": [f"{R}/t_s3ov_train.jsonl"],
          "iPhone real conv train": [f"{R}/t_real_all.jsonl"], "in-home test (193)": [f"{R}/a20_home.jsonl"],
          "synthetic V7, MacBook frames": [f"{SV}/a25/man/x1200_v7.jsonl"],
          "synthetic C2, in-home frames": [f"{SV}/a25/man/x1200_v7h1.jsonl", f"{SV}/a25/man/x1200_v7h2.jsonl"]}
cov = json.load(open(f"{SV}/a23/cov/covariates.json"))


def clip_stats(f):
    z = np.load(f, allow_pickle=True); ok = ~z["missing"].astype(bool); P = z["points"][ok].astype(np.float64)
    if len(P) < 15: return None
    wv = np.linalg.norm(P[:, 14] - P[:, 8], axis=1); w = float(np.median(wv))
    c = P[:, 8:28].mean(1) / w; step = np.linalg.norm(np.diff(c, axis=0), axis=1)
    k = 12; sm = np.stack([np.convolve(c[:, i], np.ones(k) / k, mode="valid") for i in (0, 1)], 1)
    ang = np.degrees(np.arctan2(P[:, 14, 1] - P[:, 8, 1], P[:, 14, 0] - P[:, 8, 0]))
    yaw = (np.linalg.norm(P[:, 11] - P[:, 8], axis=1) - np.linalg.norm(P[:, 11] - P[:, 14], axis=1)) / wv
    lh = np.linalg.norm(P[:, 11] - P[:, 17], axis=1) / wv
    W, H = float(z["width"]), float(z["height"]); short = min(W, H) if W > 0 and H > 0 else np.nan
    return dict(jitter=float(np.median(step)), jit90=float(np.percentile(step, 90)), drift=float(np.linalg.norm(sm.std(0))) if len(sm) > 1 else 0.0,
                roll_sd=float(ang.std()), roll=float(np.median(np.abs(ang))), yaw=float(np.median(yaw)), pitch=float(np.percentile(lh, 10)),
                mouth_frac=w / short, mouth_px=w)


K = ["jitter", "jit90", "drift", "roll_sd", "roll", "yaw", "pitch", "mouth_frac", "mouth_px"]
res, perday = {}, {}
for g, mans in GROUPS.items():
    xs = []
    for m in mans:
        for r in jl(m):
            f = r.get("video_path")
            if not f or not os.path.exists(f): continue
            s = clip_stats(f)
            if s is None: continue
            xs.append(s)
            if g.startswith("in-home"): perday.setdefault(cov.get(r["id"], {}).get("date", "?"), []).append(s)
    res[g] = {k: dict(med=float(np.median([x[k] for x in xs])), p10=float(np.percentile([x[k] for x in xs], 10)),
                      p90=float(np.percentile([x[k] for x in xs], 90))) for k in K} if xs else {}
    res[g]["n"] = len(xs); print(g, len(xs), flush=True)
day = {d: {k: float(np.median([x[k] for x in v])) for k in K} | {"n": len(v)} for d, v in sorted(perday.items())}
L = ["# 7.31.3 H0 recording conditions (median [p10, p90] over clips)", "", "| group | n | " + " | ".join(K) + " |", "|---" * (len(K) + 2) + "|"]
for g, r in res.items():
    if r["n"]: L.append(f"| {g} | {r['n']} | " + " | ".join(f"{r[k]['med']:.3g} [{r[k]['p10']:.3g}, {r[k]['p90']:.3g}]" for k in K) + " |")
L += ["", "In-home by day (medians):", "| day | n | " + " | ".join(K) + " |", "|---" * (len(K) + 2) + "|"]
for d, r in day.items(): L.append(f"| {d} | {r['n']} | " + " | ".join(f"{r[k]:.3g}" for k in K) + " |")
json.dump({"groups": res, "inhome_by_day": day}, open(f"{O}/handheld.json", "w"), indent=1)
open(f"{O}/summary.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))

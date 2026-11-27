"""A21 step 0: capture-covariate diagnostic on the 193 in-home clips (README A21). CPU only.
Errors per clip = word errors summed over the 5 A20 arm-R seeds (model alone, WiSE 0.75)."""
import json, random
from pathlib import Path
import numpy as np
SV = Path("/scratch/pa2753/synvid"); O = SV / "a21/cov"; O.mkdir(parents=True, exist_ok=True); DRAWS = 4000
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
def lap_var(g):  # Laplacian variance per frame on gray96 (0-255)
    l = -4 * g[:, 1:-1, 1:-1] + g[:, :-2, 1:-1] + g[:, 2:, 1:-1] + g[:, 1:-1, :-2] + g[:, 1:-1, 2:]
    return l.reshape(len(g), -1).var(1)
def cov(path, nwords):
    d = np.load(path, allow_pickle=True); g = d["gray96"].astype(np.float32); ok = ~d["missing"].astype(bool)
    if ok.sum() < 3: ok = np.ones(len(g), bool)
    m = d["matrix"][ok].astype(np.float64); w = float(d["width"]); h = float(d["height"]); c = d["center"][ok].astype(np.float64)
    pts = d["points"][ok].astype(np.float64); x = pts[..., 0]; xc = x.mean(1); span = np.maximum(x.max(1) - x.min(1), 1e-6)
    t = d["pts"].astype(np.float64); dt = np.diff(t); dt = dt[np.isfinite(dt) & (dt > 0)]
    ap = d["aperture"][ok].astype(np.float64)
    # crop centre (48, 48) mapped back to the source frame through the inverse affine. Correction 2026-11-12: the first version
    # used the npz "center" field, which is in normalised crop coordinates (constant ~129, 160), not frame coordinates.
    src = np.stack([np.linalg.solve(mm[:, :2], np.array([48.0, 48.0]) - mm[:, 2]) for mm in m])
    return dict(scale=float(np.median(np.hypot(m[:, 0, 0], m[:, 1, 0]))),
                roll_deg=float(np.median(np.abs(np.degrees(np.arctan2(m[:, 1, 0], m[:, 0, 0]))))),
                centre_off=float(np.median(np.hypot(src[:, 0] - w / 2, src[:, 1] - h / 2)) / w),
                asym=float(np.median(np.abs((x.max(1) - xc) - (xc - x.min(1))) / span)),
                blur_lapvar=float(np.median(lap_var(g[ok]))), brightness=float(g[ok].mean()), contrast=float(g[ok].std()),
                jitter=float(dt.std() / np.median(dt)) if len(dt) > 2 else 0.0, missing=float(d["missing"].astype(bool).mean()),
                frames_per_word=len(g) / max(nwords, 1), aperture_range=float(np.percentile(ap, 95) - np.percentile(ap, 5)))
home = jl(SV / "a20/split/roles/a20_home.jsonl")
err = {}
for s in range(1, 6):
    for r in json.loads((SV / f"a20/runs/R/seed{s}/a0.75/evaluation/a20_home.predictions.json").read_text()):
        e = err.setdefault(r["rel_path"], [0, 0]); e[0] += r["edit_distance"]; e[1] += len(r["normalized_ground_truth"].split())
rows = []
for x in home:
    e, n = err[x["rel_path"]]; rows.append(dict(id=x["take_id"], err=e, words=n, **cov(x["video_path"], n // 5)))
pool = {}
for x in jl(SV / "a20/split/roles/a20_R_train.jsonl"):
    if x["take_id"] not in pool: pool[x["take_id"]] = cov(x["video_path"], len(x["norm"].split()))
keys = [k for k in rows[0] if k not in ("id", "err", "words")]; N = len(rows); rep = {}
for k in keys:
    v = np.array([r[k] for r in rows]); order = np.argsort(v, kind="stable"); lo_i, hi_i = order[: N // 3], order[-(N // 3):]
    tag = np.zeros(N, int); tag[lo_i] = 1; tag[hi_i] = 2
    E = np.array([r["err"] for r in rows]); W = np.array([r["words"] for r in rows])
    rate = lambda idx, t: E[idx][tag[idx] == t].sum() / max(W[idx][tag[idx] == t].sum(), 1)
    allc = np.arange(N); ratio = rate(allc, 2) / max(rate(allc, 1), 1e-9)
    rng = random.Random(20261204); bs = []
    for _ in range(DRAWS):
        idx = np.array([rng.randrange(N) for _ in range(N)]); lo = rate(idx, 1)
        bs.append(rate(idx, 2) / lo if lo > 0 else float("inf"))
    bs.sort(); ci = [bs[int(0.025 * DRAWS)], bs[int(0.975 * DRAWS) - 1]]
    pv = np.array([p[k] for p in pool.values()]); iqr = max(np.percentile(pv, 75) - np.percentile(pv, 25), 1e-9)
    rep[k] = dict(low_tercile_rate=round(float(rate(allc, 1)), 4), high_tercile_rate=round(float(rate(allc, 2)), 4), ratio=round(float(ratio), 3),
                  ci95=[round(float(c), 3) for c in ci], matters=bool((ratio >= 1.5 or ratio <= 1 / 1.5) and (ci[0] > 1 or ci[1] < 1)),
                  home_median=round(float(np.median(v)), 4), pool_median=round(float(np.median(pv)), 4),
                  shift_in_pool_iqr=round(float((np.median(v) - np.median(pv)) / iqr), 2),
                  spearman=round(float(np.corrcoef(np.argsort(np.argsort(v)), np.argsort(np.argsort(E / np.maximum(W, 1))))[0, 1]), 3))
out = dict(clips=N, errors=int(sum(r["err"] for r in rows)), words=int(sum(r["words"] for r in rows)), pool_clips=len(pool), covariates=rep)
(O / "report.json").write_text(json.dumps(out, indent=1) + "\n"); (O / "clips.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
print(json.dumps(out, indent=1))

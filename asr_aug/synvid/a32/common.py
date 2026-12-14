"""PLAN 8.1 / 8.1b / 8.1a: shared loaders, landmark features, distances for the a32 similarity scorecard.

Torch only (patient crops never leave the cluster). numpy only, so it runs in any env (usr2 has numpy + torch + av).
Devcrop npz keys used: points (T, 28, 2) source pixels, missing (T,), gray96 (T, 96, 96), aperture (T,), width, height.
28-point layout (verified in devcrop.py): 8..27 = 68-pt 48..67; corners 8 / 14; outer midline 11 / 17; inner lips 22 / 26.
"""
import json, os, re
from pathlib import Path

import numpy as np

SV = Path("/scratch/pa2753/synvid"); A32 = SV / "a32"; R = SV / "a29/split/roles"
FPS = 25
V34 = Path("/scratch/th3482/Dysarthric_ASR/data/patients/semg3/sessions/2026-10-28_openvocab-v3.4")
DV34 = Path("/scratch/th3482/Dysarthric_ASR/data/patients/derived/devcrop_v34_v1")
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []
N = lambda t: " ".join(re.sub(r"[^a-z' ]", " ", (t or "").lower().replace("-", " ")).split())  # a22/j_prep.py rule
FOLD = {"2026-10-28": 1, "2026-10-29": 1, "2026-11-02": 1, "2026-10-30": 2, "2026-10-31": 2, "2026-11-03": 2, "2026-11-04": 2}
SHARE = {"mac": 706, "iph": 398, "conv": 117, "home": 193}  # observed recordings per source (master doc 3.2), 1,414 total


# ----------------------------------------------------------------------------------------------------------- sets
def b70_texts():
    return {N(r["text"]) for f in ("a21/gate/items.jsonl", "a24/conf/gate/items.jsonl") for r in jl(SV / f)}


def b70_runs():
    out = []
    for l in open(SV / "a22/b/runs.tsv"):
        if not l.strip(): continue
        name, sset, rec, seed, rows, judge = l.rstrip("\n").split("\t")[:6]
        out.append(dict(name=name, set=sset, recipe=rec, seed=int(seed), rows=rows, judge=judge,
                        rundir=None if rec == "real" else str(Path(rows).parents[2])))
    return out


def ref_rows():
    """All candidate real reference clips: dict(id, src, npz, norm, words, date, fold). Not yet filtered for B70 text."""
    pool = {r["id"]: r for r in jl(SV / "t2m2/pool/pool.jsonl")}
    cov = json.load(open(SV / "a23/cov/covariates.json"))
    out = []

    def add(src, r, npz, text):
        out.append(dict(id=r.get("id") or r.get("take_id"), src=src, npz=npz, norm=N(text), words=max(len(N(text).split()), 1)))

    for f in ("t_s3_train", "t_s3ov_train", "t_val65", "a19_s3_test", "a19_s3_oov", "a19_s3ov_test"):
        for r in jl(R / f"{f}.jsonl"): add("mac", r, r["video_path"], r.get("transcript") or r.get("raw_sentence"))
    for pid, r in pool.items():  # iPhone read v3.4 clips with t2m2 crops (gen_train + heldout)
        if r["src"] == "v34": add("iph", r, str(SV / f"t2m2/crops/npz/{pid}.npz"), r["transcript"])
    for r in jl(R / "a21_v34_test.jsonl"): add("iph", dict(id="v34test__" + r["take_id"]), r["video_path"], r["transcript"])
    for r in jl(V34 / "manifest.jsonl"):  # 8.1a.2: the 43 v3.4 val clips (not in the project manifests)
        if r.get("split") == "val": add("iph", dict(id="v34val__" + r["take_id"]), str(DV34 / f"v34ph_{r['take_id']}.npz"), r["text"])
    for r in jl(R / "t_real_all.jsonl"): add("conv", r, r["video_path"], r.get("transcript") or r.get("raw_sentence"))
    for r in jl(R / "a20_home.jsonl"):
        add("home", r, r["video_path"], r.get("transcript"))
        d = cov.get(r["id"], {}).get("date"); out[-1].update(date=d, fold=FOLD.get(d))
    lora = {Path(x["video"]).stem for x in jl(SV / "a24/s8/dataset_iphone.jsonl")}
    for r in out: r["lora"] = r["id"] in lora or r["id"].split("__", 1)[-1] in lora
    return out


def references(exclude_b70=True):
    b = b70_texts() if exclude_b70 else set()
    return [r for r in ref_rows() if r["norm"] not in b]


# ------------------------------------------------------------------------------------------------------- features
def load(npz):
    z = np.load(npz, allow_pickle=True)
    return {k: z[k] for k in z.files}


def fill_missing(P, miss):
    """Linear interpolation of points over frames with no face (devcrop holds or zeros them)."""
    P = P.astype(np.float64).copy(); ok = ~miss
    if ok.sum() < 2: return None
    t = np.arange(len(P))
    for j in range(P.shape[1]):
        for c in range(2): P[:, j, c] = np.interp(t, t[ok], P[ok, j, c])
    return P


def smooth3_edge(x):
    """3-frame mean with edge-replicate padding (8.1b.3); replaces zero-padded np.convolve(mode='same')."""
    return np.convolve(np.pad(x, 1, mode="edge"), np.ones(3) / 3, mode="valid")


def series(z):
    """Per-frame mouth series from devcrop points: inner aperture a, outer height h, width w (px), all / width."""
    miss = z["missing"].astype(bool) if "missing" in z else np.zeros(len(z["points"]), bool)
    P = fill_missing(z["points"], miss)
    if P is None: return None
    w = np.linalg.norm(P[:, 14] - P[:, 8], axis=1); w = np.where(w > 1e-6, w, np.nan)
    a = np.linalg.norm(P[:, 22] - P[:, 26], axis=1) / w
    h = np.linalg.norm(P[:, 11] - P[:, 17], axis=1) / w
    return dict(a=a, h=h, w=w, miss=miss, P=P)


def activity(a, thr, min_run=3):
    """First / last frame of runs of >= min_run consecutive velocity samples above thr (8.1b.3). v[i] = |a[i+1]-a[i]|*25."""
    s = smooth3_edge(a); v = np.abs(np.diff(s)) * FPS; hit = v > thr
    runs, i = [], 0
    while i < len(hit):
        if hit[i]:
            j = i
            while j + 1 < len(hit) and hit[j + 1]: j += 1
            if j - i + 1 >= min_run: runs.append((i, j))
            i = j + 1
        else: i += 1
    if not runs: return None, s, v
    return (runs[0][0], runs[-1][1] + 1), s, v  # start frame, end frame (inclusive)


def ema_response(f, beta):
    """|H(f)|^2 of y_t = (1 - beta) x_t + beta y_(t-1) at 25 fps."""
    w = 2 * np.pi * f / FPS
    return (1 - beta) ** 2 / (1 - 2 * beta * np.cos(w) + beta ** 2)


def welch(x, nper=64):
    x = np.asarray(x, float); x = x - x.mean()
    n = min(nper, len(x)); step = max(n // 2, 1); win = np.hanning(n)
    segs = [x[i:i + n] for i in range(0, len(x) - n + 1, step)] or [x[:n]]
    P = np.mean([np.abs(np.fft.rfft((s - s.mean()) * win)) ** 2 for s in segs], 0)
    return np.fft.rfftfreq(n, 1 / FPS), P


def spectrum_feats(a, span, ema_beta=None):
    """Unsmoothed inner aperture inside the active span (+-5 frames), Welch 1-10 Hz, divided by the EMA response."""
    s0, s1 = max(span[0] - 5, 0), min(span[1] + 6, len(a))
    x = a[s0:s1]
    if len(x) < 24: return {}
    f, P = welch(x)
    if ema_beta: P = P / np.maximum(ema_response(f, ema_beta), 1e-6)
    m = (f >= 1) & (f <= 10); b = (f >= 2) & (f <= 7)
    tot = P[m].sum()
    if tot <= 0: return {}
    return dict(band27=float(P[b].sum() / tot), centroid=float((f[m] * P[m]).sum() / tot), peak=float(f[m][np.argmax(P[m])]))


def lap_var(g):
    k = g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4 * g[1:-1, 1:-1]
    return float(k.var())


def appearance(g96, px):
    g = g96.astype(np.float64); roi = g[:, 24:72, 16:80]  # central mouth region of the aligned 96 crop
    return dict(bright=float(roi.mean()), contrast=float(roi.std(axis=(1, 2)).mean()),
                sharp=float(np.median([lap_var(f) for f in g[:, 8:88, 8:88][:: max(len(g) // 16, 1)]])), mouth_px=px)


def camera(P, z):
    """a31/handheld.py clip_stats on interpolated points (supporting assessment F6)."""
    wv = np.linalg.norm(P[:, 14] - P[:, 8], axis=1); w = float(np.median(wv))
    c = P[:, 8:28].mean(1) / w; step = np.linalg.norm(np.diff(c, axis=0), axis=1)
    k = 12; sm = np.stack([np.convolve(c[:, i], np.ones(k) / k, mode="valid") for i in (0, 1)], 1) if len(c) > k else c[:1]
    ang = np.degrees(np.arctan2(P[:, 14, 1] - P[:, 8, 1], P[:, 14, 0] - P[:, 8, 0]))
    yaw = (np.linalg.norm(P[:, 11] - P[:, 8], axis=1) - np.linalg.norm(P[:, 11] - P[:, 14], axis=1)) / wv
    W, H = float(z.get("width", np.nan)), float(z.get("height", np.nan)); short = min(W, H) if W > 0 and H > 0 else np.nan
    return dict(jitter=float(np.median(step)), drift=float(np.linalg.norm(sm.std(0))) if len(sm) > 1 else 0.0,
                roll_sd=float(ang.std()), yaw=float(np.median(yaw)), mouth_frac=w / short)


F1 = ["bright", "contrast", "sharp", "mouth_px"]
F2 = ["open_p95", "open_p5", "open_rng", "open_act", "speed_act", "nvel", "accel_act", "w_rng", "h_p95", "thick", "band27", "centroid"]
F3 = ["lead", "active", "tail", "spw", "len_pw"]
F6 = ["jitter", "drift", "roll_sd", "yaw", "mouth_frac"]


def features(z, words, thr, ema_beta=None, max_missing=0.2):
    """Per-clip feature dict (F1, F2, F3, F6) or dict(bad=reason)."""
    S = series(z)
    if S is None: return dict(bad="no face")
    if S["miss"].mean() > max_missing: return dict(bad="missing>%.0f%%" % (100 * max_missing))
    a, h, w = S["a"], S["h"], S["w"]
    if np.isnan(a).any(): return dict(bad="zero width")
    n = len(a); d = dict(frames=n, len_pw=n / FPS / words, missing=float(S["miss"].mean()))
    d.update(appearance(z["gray96"], float(np.nanmedian(w))) if "gray96" in z else {})
    d.update(camera(S["P"], z))
    span, s, v = activity(a, thr)
    if span is None:
        d["bad_span"] = True; return d
    a0, a1 = span; ins = slice(a0, a1 + 1); act_a = a[ins]
    d.update(lead=a0 / FPS, tail=(n - 1 - a1) / FPS, active=(a1 - a0 + 1) / FPS, spw=(a1 - a0 + 1) / FPS / words,
             start=a0, end=a1)
    p95, p5 = np.percentile(act_a, 95), np.percentile(act_a, 5); rng = p95 - p5
    va = v[a0:a1] if a1 > a0 else v[a0:a0 + 1]; acc = np.abs(np.diff(s[ins], 2)) * FPS * FPS
    d.update(open_p95=float(p95), open_p5=float(p5), open_rng=float(rng), open_act=float(act_a.mean()),
             speed_act=float(np.percentile(va, 95)), nvel=float(np.percentile(va, 95) / rng) if rng > 1e-6 else np.nan,
             accel_act=float(np.percentile(acc, 95)) if len(acc) else np.nan,
             w_rng=float((np.percentile(w[ins], 95) - np.percentile(w[ins], 5)) / np.median(w[ins])),
             h_p95=float(np.percentile(h[ins], 95)), thick=float(np.median(h[ins] - act_a)))
    d.update(spectrum_feats(a, span, ema_beta))
    return d


def threshold(clips_a, rng_seed=20261213, n=300, weights=None):
    """0.25 x p95 of pooled frame velocities (edge-smoothed inner aperture) over n clips sampled by source weight."""
    rr = np.random.default_rng(rng_seed); keys = list(clips_a)
    p = None
    if weights: p = np.array([weights[k] for k in keys], float); p = p / p.sum()
    pick = rr.choice(len(keys), size=min(n, len(keys)), replace=False, p=p)
    v = np.concatenate([np.abs(np.diff(smooth3_edge(clips_a[keys[i]]))) * FPS for i in pick])
    return 0.25 * float(np.percentile(v, 95))


# ------------------------------------------------------------------------------------------------------ distances
def _wcdf(v, w, grid):
    o = np.argsort(v); v, w = v[o], w[o]; c = np.cumsum(w) / w.sum()
    i = np.searchsorted(v, grid, side="right")
    return np.where(i > 0, c[np.maximum(i - 1, 0)], 0.0)


def w1(x, y, wx=None, wy=None):
    """1-D Wasserstein-1 between two (optionally weighted) empirical samples, exact via merged CDFs."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    wx = np.ones(len(x)) if wx is None else np.asarray(wx, float); wy = np.ones(len(y)) if wy is None else np.asarray(wy, float)
    kx, ky = np.isfinite(x), np.isfinite(y); x, wx, y, wy = x[kx], wx[kx], y[ky], wy[ky]
    if not len(x) or not len(y): return np.nan
    allv = np.sort(np.concatenate([x, y])); d = np.diff(allv)
    return float(np.sum(np.abs(_wcdf(x, wx, allv[:-1]) - _wcdf(y, wy, allv[:-1])) * d))


def wsd(t, w=None):
    t = np.asarray(t, float); w = np.ones(len(t)) if w is None else np.asarray(w, float); k = np.isfinite(t)
    t, w = t[k], w[k]; m = np.average(t, weights=w)
    return float(np.sqrt(np.average((t - m) ** 2, weights=w)))


def col(C, k, w=None):
    """values of feature k over clip dicts C (finite only), with matching weights."""
    v = np.array([c.get(k, np.nan) if c.get(k) is not None else np.nan for c in C], float)
    ww = np.ones(len(C)) if w is None else np.asarray(w, float); m = np.isfinite(v)
    return v[m], ww[m]


def factor_dist(X, T, keys, wT=None, sd=None):
    """Mean over features of W1(X_f, T_f) / SD_T(f) (T optionally weighted). Returns (mean, per-feature dict)."""
    per = {}
    for k in keys:
        x, _ = col(X, k); t, wt = col(T, k, wT)
        s = (sd or {}).get(k) or (wsd(t, wt) if len(t) > 1 else 0)
        per[k] = w1(x, t, None, wt) / s if s and s > 0 and len(x) and len(t) else np.nan
    vals = [v for v in per.values() if np.isfinite(v)]
    return (float(np.mean(vals)) if vals else np.nan), per


def mmd2_u(X, Y, bw=None):
    """Unbiased MMD^2, RBF kernel, bandwidth = median pairwise distance of Y if not given."""
    X = np.asarray(X, float); Y = np.asarray(Y, float)
    def sq(A, B): return np.maximum((A * A).sum(1)[:, None] + (B * B).sum(1)[None] - 2 * A @ B.T, 0)
    if bw is None:
        d = np.sqrt(sq(Y, Y)); bw = float(np.median(d[np.triu_indices(len(Y), 1)]))
    k = lambda A, B: np.exp(-sq(A, B) / (2 * bw * bw))
    m, n = len(X), len(Y); Kxx, Kyy, Kxy = k(X, X), k(Y, Y), k(X, Y)
    return float((Kxx.sum() - np.trace(Kxx)) / (m * (m - 1)) + (Kyy.sum() - np.trace(Kyy)) / (n * (n - 1)) - 2 * Kxy.mean())


def energy(X, Y):
    X = np.asarray(X, float); Y = np.asarray(Y, float)
    def md(A, B): return np.sqrt(np.maximum((A * A).sum(1)[:, None] + (B * B).sum(1)[None] - 2 * A @ B.T, 0)).mean()
    return float(2 * md(X, Y) - md(X, X) - md(Y, Y))

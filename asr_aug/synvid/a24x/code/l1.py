#!/usr/bin/env python3
"""PLAN 7.24.1 L1 as amended by 7.24a (7.24.7). Counts and statistics only (no transcript text). CPU sbatch job, never the
login node. Two modes:

  l1.py stats   per-clip capture factors of every in-home, T0 training and offline clip; writes, BEFORE any L2 decode,
                a24x/l/ref.json (L2 references + augmented training range) and a24x/l/maps.json (per-clip masked mean / SD,
                pmx permutation) and a24x/l/l1_stats.json (per-clip factors). Readout (c) coverage is computed here.
  l1.py read    after the 7.24 readout has written the per-clip reference outcomes (a24x/read/refclip.json: per-clip chain
                errors of the four Torch T0 soups and their seen-word errors / seen words): readouts (a), (b) within-day
                Spearman + Holm, (d) and the frozen reading -> a24x/l/l1.json.

Valid pixels (7.24a): frames not `missing`, centre 88 (rows / cols 4..91), and no out-of-frame source (the devcrop warp
geometry of a23_crop.py: a box pixel whose source location falls outside the camera image is black fill, not image).
Per clip: bright = mean of valid pixels; cstd = SD of valid pixels (the clip-level SD the L2 maps use); contrast = median over
valid frames of the per-frame SD of its valid pixels (7.21 definition, masked); prange = p95 - p5; flicker = median |diff of
per-frame valid mean|; sharp = median per-frame variance of the 3x3 Laplacian over pixels whose 3x3 neighbourhood is valid;
scale = median sqrt|det M[:, :2]| (mouth-size proxy); roll = median |atan2(M10, M00)| deg; + a23/cov covariates (dur_s,
missing_frac, oof88_frac, offset).
L2 references: ref_real = median (m, s) of the 112 real training rows (primary view pm); ref_all = row-weighted median over
s3 x1 + s3ov x1 + real x4 (pm_all, descriptive); home = median over the 193 in-home clips (pmh reverse control). The shift of
the median in-home clip under pm / pm_all is recorded; if pm moves both its mean and SD by < 5 %, L2 is "not testable".
Augmented range (readout (c), L2s view range): 10 draws per training row through the photometric branch of a24x/code/
s3d_video.py (copied exactly, random.Random(20261202 + row index)), rows weighted 1 / 1 / 4; p1 / p99 of bright and contrast.
usage: l1.py stats | l1.py read   (env: usr2 env python; DASR_SRC not needed)
"""
import json, math, random, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

SV = Path("/scratch/pa2753/synvid"); A = SV / "a25"; O = SV / "a24x/l"; O.mkdir(parents=True, exist_ok=True)
ROLES = A / "split/roles"
TRAIN = ["t_s3_train", "t_s3ov_train", "t_real_all"]; WT = {"t_s3_train": 1, "t_s3ov_train": 1, "t_real_all": 4}
OFFLINE = ["a19_s3_oov", "a19_s3_test", "a19_s3ov_test", "a21_v34_test", "t_val65"]
HOME = Path("/scratch/th3482/Dysarthric_ASR/data/patients/splits/semg3_rcv_20261109_v1/roles/dc_home_all.jsonl")  # read only
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
key = lambda rp: rp.split("/")[-1].removesuffix(".npz")
UV = np.arange(96, dtype=np.float64)
FACT = ["bright", "cstd", "contrast", "prange", "flicker", "sharp", "scale", "roll", "dur_s", "missing_frac", "oof88_frac", "offset"]
LIGHT = ["bright", "contrast", "cstd"]
OUTC = ["chain_wer", "seen_err"]


def oof_mask(d):
    """(T,96,96) bool: box pixel whose warp source is outside the camera image (a23_crop.geom). Frames with no finite
    matrix / centre get an all-False mask (they are missing anyway)."""
    M = d["matrix"].astype(np.float64); C = d["center"].astype(np.float64); W = float(d["width"]); H = float(d["height"])
    T = len(M); out = np.zeros((T, 96, 96), bool)
    fin = np.isfinite(M).all((1, 2)) & np.isfinite(C).all(1)
    for t in np.where(fin)[0]:
        x1, y1 = int(round(C[t, 0] - 48)), int(round(C[t, 1] - 48))
        px, py = np.meshgrid(x1 + UV, y1 + UV)  # px[v,u] = x1+u, py[v,u] = y1+v
        inv = np.linalg.inv(M[t, :, :2]); dx, dy = px - M[t, 0, 2], py - M[t, 1, 2]
        sx = inv[0, 0] * dx + inv[0, 1] * dy; sy = inv[1, 0] * dx + inv[1, 1] * dy
        out[t] = (sx < 0) | (sx >= W) | (sy < 0) | (sy >= H)
    return out


def load(path):
    d = np.load(path, allow_pickle=True)
    g = d["gray96"].astype(np.float32); miss = d["missing"].astype(bool); oof = oof_mask(d)
    return d, g, miss, oof


def masked_stats(g, miss, oof):
    """mean / SD over valid pixels (non-missing frames, centre 88, no out-of-frame source); also per-frame values."""
    gg = g[~miss][:, 4:92, 4:92]; vv = ~oof[~miss][:, 4:92, 4:92]
    if gg.size == 0 or vv.sum() < 100:
        return None
    x = gg[vv]
    fm, fs = [], []
    for f, v in zip(gg, vv):
        if v.sum() >= 50:
            fm.append(float(f[v].mean())); fs.append(float(f[v].std()))
    return dict(m=float(x.mean()), s=float(x.std()), fm=fm, fs=fs, x=x, gg=gg, vv=vv)


def lapvar(f, v):
    o = (f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:] - 4 * f[1:-1, 1:-1])
    ok = v[1:-1, 1:-1] & v[:-2, 1:-1] & v[2:, 1:-1] & v[1:-1, :-2] & v[1:-1, 2:]
    return float(o[ok].var()) if ok.sum() >= 50 else None


def factors(d, g, miss, oof):
    st = masked_stats(g, miss, oof)
    if st is None:
        return None
    M = d["matrix"][~miss].astype(np.float64); M = M[np.isfinite(M).all((1, 2))]
    sh = [s for s in (lapvar(f, v) for f, v in zip(st["gg"], st["vv"])) if s is not None]
    return dict(bright=st["m"], cstd=st["s"], contrast=float(np.median(st["fs"])) if st["fs"] else None,
                prange=float(np.percentile(st["x"], 95) - np.percentile(st["x"], 5)),
                flicker=float(np.median(np.abs(np.diff(st["fm"])))) if len(st["fm"]) > 1 else 0.0,
                sharp=float(np.median(sh)) if sh else None,
                scale=float(np.median(np.sqrt(np.abs(np.linalg.det(M[:, :, :2]))))) if len(M) else None,
                roll=float(np.median(np.abs(np.degrees(np.arctan2(M[:, 1, 0], M[:, 0, 0]))))) if len(M) else None)


def photo_draw(g, rng, s3d):
    """The photometric branch of s3d_video.train_tensor (p 0.8; contrast x0.7-1.3, brightness +-25, gamma exp(+-0.35),
    blur p 0.3, noise), copied exactly; s3d._blur is the module's own."""
    if rng.random() < 0.8:
        c = rng.uniform(0.7, 1.3); b = rng.uniform(-25, 25); gam = math.exp(rng.uniform(-0.35, 0.35))
        g = np.clip((np.clip(g, 0, 255) / 255.0) ** gam * 255.0, 0, 255)
        m = g.mean()
        g = np.clip((g - m) * c + m + b, 0, 255)
        if rng.random() < 0.3:
            g = s3d._blur(g.astype(np.float32), rng.uniform(0.3, 1.2))
        ns = rng.uniform(0, 4)
        if ns > 0.5:
            nrng = np.random.default_rng(rng.getrandbits(32))
            g = np.clip(g + nrng.normal(0, ns, g.shape), 0, 255)
    return g


def wq(v, w, q):  # weighted quantile (q in 0..1), lower interpolation on the cumulative weight
    o = np.argsort(v); v, w = np.asarray(v, float)[o], np.asarray(w, float)[o]; c = np.cumsum(w)
    return float(v[min(len(v) - 1, np.searchsorted(c, q * c[-1]))])


def stats():
    sys.path.insert(0, str(SV / "a24x/code")); import s3d_video as s3d
    cov = json.load(open(SV / "a23/cov/covariates.json"))
    fac, ms = {}, {}
    aug = {"bright": [], "contrast": [], "cstd": [], "w": []}
    for role in ["a20_home"] + TRAIN + OFFLINE:
        rows = jl(ROLES / f"{role}.jsonl")
        for i, r in enumerate(rows):
            k = key(r["rel_path"]); d, g, miss, oof = load(r["video_path"])
            f = factors(d, g, miss, oof)
            if f is None:
                continue
            c = cov.get(k, {}); f.update({x: c.get(x) for x in ("dur_s", "missing_frac", "oof88_frac", "offset")})
            fac.setdefault(role, {})[k] = f; ms.setdefault(role, {})[k] = [round(f["bright"], 4), round(f["cstd"], 4)]
            if role in TRAIN:
                rng = random.Random(20261202 + 100000 * TRAIN.index(role) + i)
                for _ in range(10):
                    st = masked_stats(photo_draw(g.copy(), rng, s3d), miss, oof)
                    if st is not None and st["fs"]:
                        aug["bright"].append(st["m"]); aug["cstd"].append(st["s"]); aug["contrast"].append(float(np.median(st["fs"])))
                        aug["w"].append(WT[role])
        print(role, len(fac.get(role, {})), "clips", flush=True)
    home = fac["a20_home"]
    assert len(home) == 193, len(home)
    real = list(fac["t_real_all"].values()); assert len(real) == 112, len(real)
    tv = [(v, WT[r]) for r in TRAIN for v in fac[r].values()]
    ref_real = dict(m=float(np.median([v["bright"] for v in real])), s=float(np.median([v["cstd"] for v in real])))
    ref_all = dict(m=wq([v["bright"] for v, _ in tv], [w for _, w in tv], 0.5), s=wq([v["cstd"] for v, _ in tv], [w for _, w in tv], 0.5))
    hm = dict(m=float(np.median([v["bright"] for v in home.values()])), s=float(np.median([v["cstd"] for v in home.values()])))
    shift = lambda R: dict(mean_rel=round((R["m"] - hm["m"]) / hm["m"], 4), sd_rel=round((R["s"] - hm["s"]) / hm["s"], 4))
    rng_ = {f: [wq(aug[f], aug["w"], 0.01), wq(aug[f], aug["w"], 0.99)] for f in ("bright", "contrast", "cstd")}
    sh = shift(ref_real)
    ref = dict(ref_real=ref_real, ref_all=ref_all, home_median=hm, n_real=len(real), n_train_rows=len(tv), weights=WT,
               shift_of_home_median=dict(pm=sh, pm_all=shift(ref_all)),
               l2_testable=bool(abs(sh["mean_rel"]) >= 0.05 or abs(sh["sd_rel"]) >= 0.05),
               aug_range_p1_p99=rng_, aug_draws=len(aug["w"]),
               definition="valid pixels = non-missing frames, centre 88, no out-of-frame warp source; m / s = mean / SD over them")
    (O / "ref.json").write_text(json.dumps(ref, indent=1) + "\n")
    hk = sorted(home); perm = hk[:]; random.Random(20261203).shuffle(perm)
    while any(a == b for a, b in zip(hk, perm)):  # a derangement, so no clip keeps its own map (fixed, seeded)
        random.Random(20261203 + sum(a == b for a, b in zip(hk, perm))).shuffle(perm)
    maps = dict(ref=ref, clips=ms, pmx_source={a: b for a, b in zip(hk, perm)},
                rule="pm: (g - m_clip) * s_ref_real / s_clip + m_ref_real on valid pixels of non-missing frames, clip 0-255; "
                     "pmx: clip i gets the (m, s) of pmx_source[i]; pmh (offline roles): target = home_median; "
                     "out-of-frame pixels stay 0 and missing frames keep their stored value (normalise to 0)")
    (O / "maps.json").write_text(json.dumps(maps) + "\n")
    cov_c = {}
    for f in ("bright", "contrast"):
        lo, hi = rng_[f]; cov_c[f] = sorted(k for k in hk if home[k][f] is not None and not lo <= home[k][f] <= hi)
    either = set(cov_c["bright"]) | set(cov_c["contrast"])
    stats_out = dict(per_clip=fac, coverage=dict(range=rng_, n_out_bright=len(cov_c["bright"]), n_out_contrast=len(cov_c["contrast"]),
                                                 share_out_either=round(len(either) / len(hk), 4), l3_trigger_c=len(either) / len(hk) >= 0.20),
                     sources={r: {f: round(float(np.median([v[f] for v in fac[r].values() if v[f] is not None])), 3) for f in LIGHT + ["sharp", "scale"]}
                              for r in fac})
    (O / "l1_stats.json").write_text(json.dumps(stats_out) + "\n")
    print(json.dumps(dict(ref=ref, coverage=stats_out["coverage"], sources=stats_out["sources"]), indent=1))


# ---------------------------------------------------------------- read
def rank(x):
    x = np.asarray(x, float); o = np.argsort(x, kind="stable"); r = np.empty(len(x)); r[o] = np.arange(len(x))
    for v in np.unique(x):
        m = x == v
        if m.sum() > 1: r[m] = r[m].mean()
    return r


def wrank(x, g):
    """within-group ranks centred and scaled to [-0.5, 0.5] (groups of one -> 0)."""
    x, g = np.asarray(x, float), np.asarray(g); out = np.zeros(len(x))
    for d in np.unique(g):
        m = g == d; n = m.sum()
        if n > 1: out[m] = rank(x[m]) / (n - 1) - 0.5
    return out


def rho_within(x, y, g):
    rx, ry = wrank(x, g), wrank(y, g)
    return float(np.corrcoef(rx, ry)[0, 1]) if rx.std() > 0 and ry.std() > 0 else float("nan")


def spearman(x, y):
    rx, ry = rank(x), rank(y)
    return float(np.corrcoef(rx, ry)[0, 1]) if rx.std() > 0 and ry.std() > 0 else float("nan")


def icc1(vals, groups):
    g = defaultdict(list)
    for v, k in zip(vals, groups): g[k].append(v)
    k, N = len(g), len(vals); gm = np.mean(vals)
    ssb = sum(len(v) * (np.mean(v) - gm) ** 2 for v in g.values()); ssw = sum(((np.asarray(v) - np.mean(v)) ** 2).sum() for v in g.values())
    msb, msw = ssb / (k - 1), ssw / (N - k); n0 = (N - sum(len(v) ** 2 for v in g.values()) / N) / (k - 1)
    return float((msb - msw) / (msb + (n0 - 1) * msw))


def holm(ps):
    o = sorted(range(len(ps)), key=lambda i: ps[i]); adj = [0.0] * len(ps); run = 0.0
    for j, i in enumerate(o):
        run = max(run, min(1.0, (len(ps) - j) * ps[i])); adj[i] = run
    return adj


def read():
    st = json.load(open(O / "l1_stats.json")); home = st["per_clip"]["a20_home"]
    rc = json.load(open(SV / "a24x/read/refclip.json"))  # {clip: {chain_err, words, seen_err, seen_words}} mean over 4 Torch T0 soups
    day = {key(r["rel_path"]): r["date"][5:] for r in jl(HOME)}
    ks = sorted(home); assert len(ks) == 193 and all(k in rc for k in ks)
    y = {"chain_wer": {k: rc[k]["chain_err"] / rc[k]["words"] for k in ks},
         "seen_err": {k: (rc[k]["seen_err"] / rc[k]["seen_words"]) if rc[k]["seen_words"] else None for k in ks}}
    D = sorted(set(day[k] for k in ks)); out = dict(n_home=len(ks), per_day={}, icc={}, within={}, between_day={}, rank_1029={})
    for dd in D:
        kd = [k for k in ks if day[k] == dd]
        out["per_day"][dd] = dict(clips=len(kd), chain_err=round(sum(rc[k]["chain_err"] for k in kd), 2), words=int(sum(rc[k]["words"] for k in kd)),
                                  **{f: round(float(np.median([home[k][f] for k in kd if home[k][f] is not None])), 4) for f in FACT
                                     if any(home[k][f] is not None for k in kd)})
    tests = []
    for f in FACT:
        kk = [k for k in ks if home[k][f] is not None]
        out["icc"][f] = round(icc1([home[k][f] for k in kk], [day[k] for k in kk]), 3)
        med = {dd: out["per_day"][dd].get(f) for dd in D}
        out["rank_1029"][f] = 1 + sorted(D, key=lambda dd: med[dd]).index("10-29")
        dw = {dd: out["per_day"][dd]["chain_err"] / out["per_day"][dd]["words"] for dd in D}
        out["between_day"][f] = round(spearman([med[dd] for dd in D], [dw[dd] for dd in D]), 3)
        for oc in OUTC:
            k2 = [k for k in kk if y[oc][k] is not None]
            x = np.array([home[k][f] for k in k2]); yy = np.array([y[oc][k] for k in k2]); g = np.array([day[k] for k in k2])
            r0 = rho_within(x, yy, g)
            signs = {dd: spearman(x[g == dd], yy[g == dd]) for dd in D if (g == dd).sum() >= 3}
            nsame = sum(1 for v in signs.values() if np.isfinite(v) and np.sign(v) == np.sign(r0))
            rs = np.random.RandomState(0); bo, pe = [], []
            idx_d = {dd: np.where(g == dd)[0] for dd in D}
            for _ in range(10000):  # clip bootstrap stratified by day
                i = np.concatenate([rs.choice(ix, len(ix)) for ix in idx_d.values() if len(ix)]); bo.append(rho_within(x[i], yy[i], g[i]))
            for _ in range(10000):  # permutation within day -> two-sided p
                yp = yy.copy()
                for ix in idx_d.values(): yp[ix] = yy[rs.permutation(ix)]
                pe.append(abs(rho_within(x, yp, g)) >= abs(r0) - 1e-12)
            bo = np.asarray(bo); bo = bo[np.isfinite(bo)]
            tests.append((f, oc)); out["within"][f"{f}|{oc}"] = dict(n=len(k2), rho=round(r0, 3), ci=[round(float(np.percentile(bo, 2.5)), 3),
                                                                     round(float(np.percentile(bo, 97.5)), 3)], p=float((1 + sum(pe)) / 10001),
                                                                     same_sign_days=nsame, days=len(signs))
    adj = holm([out["within"][f"{f}|{oc}"]["p"] for f, oc in tests])
    for (f, oc), p in zip(tests, adj):
        w = out["within"][f"{f}|{oc}"]; w["p_holm"] = round(p, 4)
        w["candidate"] = bool(abs(w["rho"]) >= 0.20 and p < 0.05 and w["same_sign_days"] >= 5)
    cand = sorted({f for f, oc in tests if out["within"][f"{f}|{oc}"]["candidate"]})
    out["coverage"] = st["coverage"]
    out["reading"] = dict(lighting_candidate=[f for f in cand if f in LIGHT], other_capture_candidate=[f for f in cand if f not in LIGHT],
                          l3_trigger_c=st["coverage"]["l3_trigger_c"],
                          note="within-day only; a day-level link is not testable with 7 days; 10-29 rank descriptive (day chosen post hoc)")
    (O / "l1.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(dict(reading=out["reading"], icc=out["icc"], rank_1029=out["rank_1029"], between_day=out["between_day"]), indent=1))
    for t, v in out["within"].items(): print(t, v)


if __name__ == "__main__":
    {"stats": stats, "read": read}[sys.argv[1]]()

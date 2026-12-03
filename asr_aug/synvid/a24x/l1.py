#!/usr/bin/env python3
"""DRAFT, written before amendment 7.24a: must be updated to 7.24.7 (within-day Spearman + Holm, ref_real, oof-masked
clip stats, maps.json, augmented-range coverage) before it is run. Not run.
PLAN 7.24.1 L1: is lighting (global photometrics) or another capture factor behind the in-home day effect? Descriptive, CPU,
counts and statistics only (no transcript text). Also writes the L2 reference (a24x/l/ref.json) BEFORE any L2 decode.
Per clip, from the decode crop (npz gray96, centre 88 = cols/rows 4..91, frames not `missing`):
  bright = mean grey; cstd = SD of all valid pixels (the clip-level SD the L2 `pm` map uses); contrast = median per-frame SD (7.21 /
  a24 collect.py `contrast_D` definition); prange = p95 - p5; flicker = median |diff of per-frame mean|; sharp = median per-frame
  Laplacian variance (valid region); scale = median sqrt|det M[:, :2]| (devcrop warp scale = mouth size proxy); roll = median
  |atan2(M10, M00)| in degrees (in-plane head roll). Joined with a23/cov/covariates.json (7.23.2): dur_s, missing_frac, oof88_frac, offset.
Errors: per-clip chain / plain of the three T0-recipe soups (stock, T0t, T0tR2) from a23/score/final723.json; reference = their mean.
Seen-word errors per clip from the stock chain hypotheses (a22/e/chain_T0.json), U = words absent from T training text (as vocab_check.py).
Readouts (7.24.1): (a) per-day medians + one-way ICC(1) by day; (b) Spearman vs reference chain errors / word and vs stock seen-word
errors / seen words, clip bootstrap 10k seed 0; (c) share of in-home clips outside the training range after the photometric aug;
(d) 10-29 rank among the 7 days. Frozen reading printed at the end.
usage: l1.py   (env DASR_SRC for the normaliser; run as a CPU sbatch job, never on the login node)"""
import json, re, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

SV = Path("/scratch/pa2753/synvid"); A = SV / "a25"; O = SV / "a24x/l"; O.mkdir(parents=True, exist_ok=True)
ROLES = A / "split/roles"
TRAIN = ["t_s3_train", "t_s3ov_train", "t_real_all"]; WT = {"t_s3_train": 1, "t_s3ov_train": 1, "t_real_all": 4}  # T0 row weights
OFFLINE = ["a19_s3_oov", "a19_s3_test", "a19_s3ov_test", "a21_v34_test", "t_val65"]
HOME = Path("/scratch/th3482/Dysarthric_ASR/data/patients/splits/semg3_rcv_20261109_v1/roles/dc_home_all.jsonl")  # read only
SOUPS = ["stock", "T0t", "T0tR2"]
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
key = lambda rp: rp.split("/")[-1].removesuffix(".npz")
W = lambda t: re.sub(r"[^a-z' ]", " ", t.lower()).split()
LAP = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], np.float32)
FACT = ["bright", "cstd", "contrast", "prange", "flicker", "sharp", "scale", "roll", "dur_s", "missing_frac", "oof88_frac", "offset"]
LIGHT = ["bright", "contrast", "cstd"]


def lapvar(f):
    o = sum(LAP[i, j] * f[i:i + f.shape[0] - 2, j:j + f.shape[1] - 2] for i in range(3) for j in range(3))
    return float(o.var())


def photo(path):
    d = np.load(path, allow_pickle=True); miss = d["missing"].astype(bool)
    g = d["gray96"][~miss][:, 4:92, 4:92].astype(np.float32)
    if len(g) == 0:
        return None
    fm = g.reshape(len(g), -1).mean(1)
    M = d["matrix"][~miss].astype(np.float64); M = M[np.isfinite(M).all((1, 2))]
    return dict(bright=float(g.mean()), cstd=float(g.std()), contrast=float(np.median(g.reshape(len(g), -1).std(1))),
                prange=float(np.percentile(g, 95) - np.percentile(g, 5)),
                flicker=float(np.median(np.abs(np.diff(fm)))) if len(fm) > 1 else 0.0,
                sharp=float(np.median([lapvar(f) for f in g])),
                scale=float(np.median(np.sqrt(np.abs(np.linalg.det(M[:, :, :2]))))) if len(M) else None,
                roll=float(np.median(np.abs(np.degrees(np.arctan2(M[:, 1, 0], M[:, 0, 0]))))) if len(M) else None)


def align(ref, hyp):  # copy of vocab_check.align / e22 (vocab_check runs its analysis at import, so not imported)
    n, m = len(ref), len(hyp); D = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1): D[i][0] = i
    for j in range(m + 1): D[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i][j] = min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    i, j, ops, ins = n, m, [None] * n, 0
    while i or j:
        if i and j and D[i][j] == D[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops[i - 1] = "ok" if ref[i - 1] == hyp[j - 1] else "sub"; i, j = i - 1, j - 1
        elif i and D[i][j] == D[i - 1][j] + 1:
            ops[i - 1] = "del"; i -= 1
        else:
            ins += 1; j -= 1
    return ops, ins, D[n][m]


def wmedian(v, w):
    o = np.argsort(v); v, w = np.asarray(v)[o], np.asarray(w, float)[o]; c = np.cumsum(w)
    return float(v[np.searchsorted(c, c[-1] / 2)])


def rank(x):
    x = np.asarray(x, float); o = np.argsort(x, kind="stable"); r = np.empty(len(x)); r[o] = np.arange(len(x))
    for v in np.unique(x):  # average ties
        m = x == v
        if m.sum() > 1: r[m] = r[m].mean()
    return r


def spearman(x, y):
    rx, ry = rank(x), rank(y)
    return float(np.corrcoef(rx, ry)[0, 1]) if rx.std() > 0 and ry.std() > 0 else float("nan")


def boot_rho(x, y, n=10000):
    x, y = np.asarray(x, float), np.asarray(y, float); rs = np.random.RandomState(0); out = []
    for _ in range(n):
        i = rs.randint(0, len(x), len(x)); out.append(spearman(x[i], y[i]))
    out = np.asarray(out); out = out[np.isfinite(out)]
    return spearman(x, y), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def icc1(vals, groups):  # one-way random-effects ICC(1), unequal group sizes (ANOVA estimator)
    g = defaultdict(list)
    for v, k in zip(vals, groups): g[k].append(v)
    k, N = len(g), len(vals); gm = np.mean(vals)
    ssb = sum(len(v) * (np.mean(v) - gm) ** 2 for v in g.values()); ssw = sum(((np.asarray(v) - np.mean(v)) ** 2).sum() for v in g.values())
    msb, msw = ssb / (k - 1), ssw / (N - k); n0 = (N - sum(len(v) ** 2 for v in g.values()) / N) / (k - 1)
    return float((msb - msw) / (msb + (n0 - 1) * msw))


def main():
    cov = json.load(open(SV / "a23/cov/covariates.json"))
    rows = {}
    for role in ["a20_home"] + TRAIN + OFFLINE:
        for r in jl(ROLES / f"{role}.jsonl"):
            k = key(r["rel_path"]); p = photo(r["video_path"])
            if p is None:
                continue
            c = cov.get(k, {}); p.update({f: c.get(f) for f in ("dur_s", "missing_frac", "oof88_frac", "offset")})
            rows.setdefault(role, {})[k] = p
    # L2 reference (frozen before any L2 decode): row-weighted median over T0 training rows; home median for the reverse control pmh
    tv = [(v, WT[r]) for r in TRAIN for v in rows[r].values()]
    ref = dict(m_ref=wmedian([v["bright"] for v, _ in tv], [w for _, w in tv]), s_ref=wmedian([v["cstd"] for v, _ in tv], [w for _, w in tv]),
               m_home=float(np.median([v["bright"] for v in rows["a20_home"].values()])),
               s_home=float(np.median([v["cstd"] for v in rows["a20_home"].values()])),
               n_train_rows=len(tv), weights=WT, definition="per-clip mean / SD over all valid pixels of the centre-88 decode crop")
    (O / "ref.json").write_text(json.dumps(ref, indent=1)); print("ref", ref, flush=True)

    sc = json.load(open(SV / "a23/score/final723.json"))["per_clip"]
    day = {key(r["rel_path"]): r["date"][5:] for r in jl(HOME)}
    words = {k: v["ref_words"] for k, v in cov.items() if v.get("role") == "a20_home"}
    train_w = set()
    for role in TRAIN:
        for r in jl(ROLES / f"{role}.jsonl"): train_w |= set(W(r.get("transcript") or ""))
    ch =json.load(open(SV / "a22/e/chain_T0.json")); ch = ch[list(ch)[0]]["hyp_chain"]
    P = {key(x["rel_path"]): x["normalized_ground_truth"].split() for x in json.load(open(A / "runs/T0/soup/a0.75/evaluation/a20_home.predictions.json"))}
    home = rows["a20_home"]; ks = sorted(home)
    assert len(ks) == 193 and all(all(k in sc[s] for s in SOUPS) for k in ks), "clip sets differ"
    refc = {k: np.mean([sc[s][k][1] for s in SOUPS]) for k in ks}
    seen = {}
    for k in ks:
        ops, _, _ = align(P[k], ch[k].split()); sw = [o for w, o in zip(P[k], ops) if w in train_w]
        seen[k] = (sum(o != "ok" for o in sw) / len(sw)) if sw else np.nan
    out = dict(n_home=len(ks), ref=ref, per_day={}, icc={}, spearman={}, coverage={}, rank_1029={})
    D = sorted(set(day[k] for k in ks))
    for d in D:
        kd = [k for k in ks if day[k] == d]
        out["per_day"][d] = dict(clips=len(kd), chain_ref=round(sum(refc[k] for k in kd), 2), words=int(sum(words[k] for k in kd)),
                                 **{f: round(float(np.median([home[k][f] for k in kd if home[k][f] is not None])), 4) for f in FACT
                                    if any(home[k][f] is not None for k in kd)})
    for f in FACT:
        kk = [k for k in ks if home[k][f] is not None]
        out["icc"][f] = round(icc1([home[k][f] for k in kk], [day[k] for k in kk]), 3)
        x = [home[k][f] for k in kk]
        rho, lo, hi = boot_rho(x, [refc[k] / words[k] for k in kk])
        kk2 = [k for k in kk if np.isfinite(seen[k])]
        rho2, lo2, hi2 = boot_rho([home[k][f] for k in kk2], [seen[k] for k in kk2])
        out["spearman"][f] = dict(n=len(kk), rho_wer=round(rho, 3), ci_wer=[round(lo, 3), round(hi, 3)],
                                  n_seen=len(kk2), rho_seen_stock=round(rho2, 3), ci_seen_stock=[round(lo2, 3), round(hi2, 3)])
        med = {d: out["per_day"][d].get(f) for d in D}
        order = sorted(D, key=lambda d: med[d]); out["rank_1029"][f] = 1 + order.index("10-29")
    tb = np.array([v["bright"] for r in TRAIN for v in rows[r].values()]); tc = np.array([v["contrast"] for r in TRAIN for v in rows[r].values()])
    blo, bhi = np.percentile(tb, 1) - 25, np.percentile(tb, 99) + 25; clo, chi = np.percentile(tc, 1) * 0.7, np.percentile(tc, 99) * 1.3
    outb = [k for k in ks if not blo <= home[k]["bright"] <= bhi]; outc = [k for k in ks if not clo <= home[k]["contrast"] <= chi]
    out["coverage"] = dict(bright_range=[round(blo, 1), round(bhi, 1)], contrast_range=[round(clo, 2), round(chi, 2)],
                           n_out_bright=len(outb), n_out_contrast=len(outc), share_out_either=round(len(set(outb) | set(outc)) / len(ks), 4))
    out["sources"] = {r: {f: round(float(np.median([v[f] for v in rows[r].values() if v[f] is not None])), 3) for f in LIGHT + ["scale", "sharp"]}
                      for r in rows}
    sig = lambda f: abs(out["spearman"][f]["rho_wer"]) >= 0.20 and (out["spearman"][f]["ci_wer"][0] > 0 or out["spearman"][f]["ci_wer"][1] < 0)
    ext = lambda f: out["rank_1029"][f] in (1, len(D))
    light = [f for f in ("bright", "contrast") if sig(f) or ext(f)]
    other = [f for f in FACT if f not in LIGHT and (sig(f) or ext(f))]
    out["reading"] = dict(lighting_candidate=bool(light), lighting_why=light, other_capture_candidate=bool(other), other_why=other,
                          l3_trigger_coverage=out["coverage"]["share_out_either"] >= 0.20)
    (O / "l1.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("icc", "rank_1029", "coverage", "reading")}, indent=1))
    for f in FACT: print(f, out["spearman"][f])
    for d in D: print(d, out["per_day"][d])


if __name__ == "__main__":
    main()

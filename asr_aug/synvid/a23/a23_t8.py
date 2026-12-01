#!/usr/bin/env python3
"""PLAN 7.23.11 T8 (+ amendment 7.23.11a): Qwen2.5-3B vs Qwen2.5-0.5B as the chain re-ranker, on the n-best of the five
4-seed soups. Reads two a23_chain.py reports over the same prediction files: --small (0.5B, a23/score/t7.json) and --big
(3B), plus both LM caches. Counts only.
Guards (7.23.11a): same offline pool (255 clips, same roles, same offline plain); the 3B cache must hold different LM scores
than the 0.5B cache (no silent reuse); per soup, clips whose chain count changed are printed.
Exploratory, NOT a pass criterion (7.23.11a): label-free scale ratio r = median within-clip SD of 3B LM scores / that of 0.5B
over the stock in-home top-10 candidates; chain re-picked at lam = 0.5 / r for both LMs' n-best. The re-pick code must first
reproduce both reports' lam 0.5 chain counts exactly, otherwise the exploratory row is skipped.
usage: a23_t8.py --small t7.json --big t8.json --preds-dirs stock=DIR ... [--cache-small DIR --cache-big DIR]"""
import argparse, ast, json, statistics as st, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/scratch/pa2753/synvid/a25/code")
MEM = ["stock", "T0t", "T6oof", "T0tR2", "T6oofR2"]; TOPK, LAM = 10, 0.5
ap = argparse.ArgumentParser(); ap.add_argument("--small", required=True); ap.add_argument("--big", required=True)
ap.add_argument("--cache-small", default="/scratch/pa2753/synvid/a23/lm"); ap.add_argument("--cache-big", default="/scratch/pa2753/synvid/a23/lm3b")
ap.add_argument("--preds-dirs", nargs="*", default=[]); ap.add_argument("--boot", type=int, default=10000); a = ap.parse_args()
S, L = json.load(open(a.small)), json.load(open(a.big))
assert S["baseline"] == L["baseline"] == "stock", (S["baseline"], L["baseline"])
assert S.get("dtype") == L.get("dtype") == "fp32", (S.get("dtype"), L.get("dtype"))
so, lo_ = S["files"]["stock"], L["files"]["stock"]
assert so["offline"]["n_clips"] == lo_["offline"]["n_clips"] == 255 and so["offline_roles"] == lo_["offline_roles"] \
    and so["offline"]["plain"]["err"] == lo_["offline"]["plain"]["err"], "offline pools differ"
cs_ = json.load(open(f"{a.cache_small}/stock.a20_home.fp32.json")); cb_ = json.load(open(f"{a.cache_big}/stock.a20_home.fp32.json"))
common = [(c, k) for c in cs_ for k in cs_[c] if k in cb_.get(c, {})]
ndiff = sum(1 for c, k in common if abs(cs_[c][k] - cb_[c][k]) > 1e-6)
print(f"cache check: {len(common)} shared (clip, candidate) LM scores, {ndiff} differ between 0.5B and 3B", flush=True)
assert common and ndiff > 0.5 * len(common), "3B cache looks like the 0.5B scores (silent reuse?)"


def boot(d):
    d = np.asarray(d, float); s = d[np.random.RandomState(0).randint(0, len(d), (a.boot, len(d)))].sum(1)
    return float(d.sum()), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


diff, pcs = {}, {}
for t in MEM:
    ps, pl = S["per_clip"][t], L["per_clip"][t]
    assert set(ps) == set(pl) and len(ps) == 193, (t, len(ps), len(pl))
    assert all(ps[c][0] == pl[c][0] for c in ps), f"{t}: plain differs between reports (different prediction files?)"
    pcs[t] = {c: pl[c][1] - ps[c][1] for c in ps}
    cs, cl = sum(v[1] for v in ps.values()), sum(v[1] for v in pl.values()); diff[t] = cl - cs
    print(f"{t:8s} plain {sum(v[0] for v in ps.values())} chain 0.5B {cs} 3B {cl} diff {cl - cs:+d}; clips changed: "
          f"{sum(1 for v in pcs[t].values() if v < 0)} better, {sum(1 for v in pcs[t].values() if v > 0)} worse", flush=True)
clips = sorted(pcs["stock"])
d0, lo, hi = boot([pcs["stock"][c] for c in clips])
others = [diff[t] for t in MEM[1:]]
offs, offl = so["offline"]["lm_w0"]["err"], lo_["offline"]["lm_w0"]["err"]
pd, plo, phi = boot([sum(pcs[t][c] for t in MEM) for c in clips])
c1 = diff["stock"] <= -8; c2 = hi < 0; c3 = all(x <= 0 for x in others) and np.mean(others) <= -5; c4 = offl <= offs
print(f"T8 {'PASS' if all([c1, c2, c3, c4]) else 'FAIL'}: (1) stock 3B - 0.5B {diff['stock']:+d} (<= -8) [{c1}]; "
      f"(2) paired CI [{lo:.0f}, {hi:.0f}] upper < 0 [{c2}]; (3) other soups {others} each <= 0, mean {np.mean(others):+.1f} (<= -5) [{c3}]; "
      f"(4) offline pooled chain 3B {offl} <= 0.5B {offs} [{c4}]", flush=True)
print(f"T8 descriptive: pooled 5-soup per-clip sum (correlated checks on the same clips) {pd:+.0f} CI [{plo:.0f}, {phi:.0f}]; "
      f"offline (3B, 0.5B) per soup { {t: (L['files'].get(t, {}).get('offline', {}).get('lm_w0', {}).get('err'), S['files'].get(t, {}).get('offline', {}).get('lm_w0', {}).get('err')) for t in MEM} }", flush=True)

# ---- exploratory (7.23.11a): label-free LM scale ratio, re-pick at lam = 0.5 / r. Not a pass criterion.
from s3d_lmrescore import norm  # noqa: E402  (same normaliser as a23_chain.load)


def lev(r, h):
    r, h = r.split(), h.split(); prev = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        cur = [i] + [0] * len(h)
        for j in range(1, len(h) + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r[i - 1] != h[j - 1]))
        prev = cur
    return prev[-1]


sd = lambda cache: st.median([float(np.std(list(v.values()))) for v in cache.values() if len(v) > 1])
r = sd(cb_) / sd(cs_); lam2 = LAM / r
print(f"exploratory: median within-clip SD of LM scores 3B {sd(cb_):.3f} / 0.5B {sd(cs_):.3f} = r {r:.3f}; lam' = 0.5 / r = {lam2:.3f}", flush=True)
pdirs = dict(x.split("=", 1) for x in a.preds_dirs)
if set(pdirs) >= set(MEM):
    out, ok = {}, True
    for t in MEM:
        P = json.load(open(f"{pdirs[t]}/a20_home.predictions.json"))
        for tag, cdir, R_ in (("0.5B", a.cache_small, S), ("3B", a.cache_big, L)):
            cache = json.load(open(f"{cdir}/{t}.a20_home.fp32.json")); e = {LAM: 0, lam2: 0}
            for x in P:
                nb, sc = x["nbest"], x["nbest_scores"]
                if isinstance(nb, str): nb, sc = ast.literal_eval(nb), ast.literal_eval(sc)
                clip = x["rel_path"].split("/")[-1].removesuffix(".npz"); c = {}
                for tx, s in zip(nb, sc):
                    k = norm(tx)
                    if k and k not in c and len(c) < TOPK: c[k] = float(s)
                if not c: c[norm(x["normalized_prediction"])] = 0.0
                for lam in e:
                    best = max(c, key=lambda k: c[k] + lam * cache[clip][k])
                    e[lam] += lev(x["normalized_ground_truth"], best)
            ref = sum(v[1] for v in R_["per_clip"][t].values())
            if e[LAM] != ref:
                ok = False; print(f"exploratory SKIPPED: re-pick at 0.5 gives {e[LAM]} for {t} {tag}, report says {ref}", flush=True); break
            out[(t, tag)] = e[lam2]
        if not ok: break
    if ok:
        print("exploratory chain at lam' (0.5B, 3B): " + ", ".join(f"{t} ({out[(t, '0.5B')]}, {out[(t, '3B')]})" for t in MEM), flush=True)
else:
    print("exploratory re-pick skipped: --preds-dirs not given for all five soups", flush=True)

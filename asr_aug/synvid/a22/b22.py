"""PLAN 7.22 B: benchmark B70 = heldout30 (a_*) + conf40 (c_*), recipes x seeds 1/3/5 + real, scored by two judges:
stock USR 2.0 (existing judge.jsonl next to each rows.jsonl) and J (Tianyu recipe without the B70 sentences, soup +
WiSE 0.75, a22/runs/J/soup/wise_a0.75.pth; same judge.py decode, beam 40 / CTC 0.1, only the weights differ).
  b22.py list     -> a22/b/runs.tsv (name, set, recipe, seed, rows, stock judge); twin dirs resolved to the complete one
  b22.py collect  -> a22/b/b22.json + table on stdout (counts and WER only, no text)
Per recipe and judge: mean per-clip WER (capped 1) and corpus WER, per set and B70. Pairwise: per-sentence 3-seed mean,
paired bootstrap over sentences (10k, seed 20261226), "better" = CI upper < 0 (frozen in PLAN 7.22.2 B). Sentences
missing in a run (generation drop) are left out of that run's mean and out of any pair that needs them.
Devcrop-invalid clips (> 5 % missing) are scored like every clip (A24 gate precedent); "J_valid" repeats J on valid
clips only (secondary) and validity per recipe is reported.
Generator pick (frozen): lowest J mean on B70; if its CI vs the runner-up includes 0, the higher ApNet speed; default C4."""
import json, os, sys, zlib
from pathlib import Path

import numpy as np

SV = "/scratch/pa2753/synvid"; A = f"{SV}/a24"; OUT = Path(f"{SV}/a22/b"); OUT.mkdir(parents=True, exist_ok=True)
JD = OUT / "J"
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []
H = {"zs2": [f"{SV}/a21/ltx", f"{A}/s4/seed3", f"{A}/s4/seed5"], "k1a": [f"{A}/k/k1a", f"{A}/k/k1a_s3", f"{A}/k/k1a_s5"],
     "c4": [f"{A}/c/c4_s{s}" for s in (1, 3, 5)], "v4": [f"{A}/v/v4_s{s}" for s in (1, 3, 5)],
     "v7": [f"{A}/v/v7_s{s}" for s in (1, 3, 5)]}
C = {r: [f"{A}/conf/{r if r != 'zs2' else 'zs'}_s{s}" for s in (1, 3, 5)] for r in ("zs2", "k1a", "c4", "v4", "v7")}
# C1 (PLAN 7.22): C4 with in-home first frames, same sentences
H["c4home"] = [f"{SV}/a22/c1/h_s{s}" for s in (1, 3, 5)]; C["c4home"] = [f"{SV}/a22/c1/c_s{s}" for s in (1, 3, 5)]
# C1O (PLAN 7.25): O = MacBook framing + outpainted surround, R = C1 crop rule fixed (no generated pixels)
for _a in ("O", "R"):
    H[f"c4home{_a}"] = [f"{SV}/a22/c1o/{_a}_h_s{s}" for s in (1, 3, 5)]; C[f"c4home{_a}"] = [f"{SV}/a22/c1o/{_a}_c_s{s}" for s in (1, 3, 5)]
# PLAN 7.26a G1 2x2 (C4 settings): LoRA S8b (c4*) or S8c (iPhone LoRA retrained on corrected-mouth-y crops) x first frames
# C4 or x-fixed (C4 MacBook frames re-cut with the mouth x at the S8b training median); c4x = S8b + x-fixed, s8cx = S8c + x-fixed
H["s8c"] = [f"{SV}/a26/s8c/gate_h_s{s}" for s in (1, 3, 5)]; C["s8c"] = [f"{SV}/a26/s8c/gate_c_s{s}" for s in (1, 3, 5)]
for _r in ("c4x", "s8cx"):
    H[_r] = [f"{SV}/a26/g1x/{_r}_h_s{s}" for s in (1, 3, 5)]; C[_r] = [f"{SV}/a26/g1x/{_r}_c_s{s}" for s in (1, 3, 5)]
RECIPES = ["real", "zs2", "k1a", "c4", "v4", "v7", "c4home", "c4homeR", "c4homeO", "s8c", "c4x", "s8cx"]  # R before O: pair keys c4homeO-c4homeR = O - R
B22_OUT = os.environ.get("B22_OUT", "b22.json")  # PLAN 7.25 writes b22_c1o.json so the 7.22 record stays as written


def resolve(d):
    """a run dir or its _a100 / _pre twin (V7 conf40 = a24/conf/v7_s*_pre, PLAN 7.20b), whichever has a complete stock judge (judge lines == rows; judge.py scores every
    row, devcrop-invalid ones included, as in the A24 gates; validity is reported separately)."""
    for x in (d, d + "_a100", d + "_pre"):
        rows = jl(f"{x}/g5/a/rows.jsonl")
        if rows and len(jl(f"{x}/g5/a/judge.jsonl")) == len(rows): return x
    return None


def runs():
    out = [("real_h", "h", "real", 0, f"{SV}/t2m2/g4/real_a"), ("real_c", "c", "real", 0, f"{A}/conf/g4/real_a")]
    for st, M in (("h", H), ("c", C)):
        for r, ds in M.items():
            for s, d in zip((1, 3, 5), ds):
                x = resolve(d)
                if x: out.append((f"{r}_{st}_s{s}", st, r, s, f"{x}/g5/a"))
    return out


if sys.argv[1] == "list":
    R = runs()
    (OUT / "runs.tsv").write_text("".join(f"{n}\t{st}\t{r}\t{s}\t{d}/rows.jsonl\t{d}/judge.jsonl\n" for n, st, r, s, d in R))
    print(len(R), "runs complete:", " ".join(n for n, *_ in R)); sys.exit(0)

R = runs(); res = {"runs": {}, "recipes": {}, "pairs": {}, "validity": {}}
inval = set()  # (recipe, sid, seed) of devcrop-invalid clips (> 5 % missing frames): all-clips is primary, valid-only secondary
for n, st, r, s, d in R:
    rows = jl(f"{d}/rows.jsonl"); bad = [x["sid"] for x in rows if not x.get("valid", True)]
    inval |= {(r, b, s) for b in bad}; v = res["validity"].setdefault(r, [0, 0]); v[0] += len(rows) - len(bad); v[1] += len(rows)
per = {}  # (judge, recipe) -> {sid: [wer_cap1 per seed]}; judge "J_valid" = J on devcrop-valid clips only
for n, st, r, s, d in R:
    for jname, path in (("stock", f"{d}/judge.jsonl"), ("J", f"{JD}/{n}.jsonl")):
        J = jl(path)
        if not J: continue
        sid = lambda x: x.get("sid") or x["take_id"]
        res["runs"].setdefault(n, {})[jname] = dict(n=len(J), mean=round(float(np.mean([x["wer_cap1"] for x in J])), 4),
                                                   corpus=round(sum(x["errors"] for x in J) / sum(x["ref_words"] for x in J), 4))
        for x in J: per.setdefault((jname, r), {}).setdefault(sid(x), []).append(x["wer_cap1"])
        if jname == "J":
            for x in J:
                if (r, sid(x), s) not in inval: per.setdefault(("J_valid", r), {}).setdefault(sid(x), []).append(x["wer_cap1"])
rng = np.random.default_rng(20261226)
for (jname, r), d in sorted(per.items()):
    m = {k: float(np.mean(v)) for k, v in d.items()}
    for st in ("h", "c", "B70"):
        ks = [k for k in m if st == "B70" or k.startswith(st[0] if st != "h" else "a")]
        if ks: res["recipes"].setdefault(jname, {}).setdefault(r, {})[st] = dict(n=len(ks), mean=round(float(np.mean([m[k] for k in ks])), 4))
for jname in ("stock", "J", "J_valid"):
    rec = [r for r in RECIPES if (jname, r) in per]
    for i, r1 in enumerate(rec):
        for r2 in rec[i + 1:]:
            a_, b_ = per[(jname, r1)], per[(jname, r2)]; ks = sorted(set(a_) & set(b_))
            if len(ks) < 10: continue
            d = np.array([np.mean(b_[k]) - np.mean(a_[k]) for k in ks])
            # PLAN 7.25: one RNG per pair (order-independent CIs); b22.json of 7.22 used one shared stream (kept as written)
            pr = np.random.default_rng([20261226, zlib.crc32(f"{jname}|{r1}|{r2}".encode())])
            bs = d[pr.integers(0, len(d), size=(10000, len(d)))].mean(1)
            res["pairs"].setdefault(jname, {})[f"{r2}-{r1}"] = dict(n=len(ks), diff=round(float(d.mean()), 4),
                                                                   ci=[round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)])
            # PLAN 7.26a: the same pair per set (heldout30 = a_*, conf40 = c_*), own RNG per (pair, set); B70 keys above unchanged
            for st, pf in (("h", "a"), ("c", "c")):
                ix = [i for i, k in enumerate(ks) if k.startswith(pf)]
                if len(ix) < 10: continue
                ds = d[ix]; ps = np.random.default_rng([20261226, zlib.crc32(f"{jname}|{r1}|{r2}|{st}".encode())])
                bss = ds[ps.integers(0, len(ds), size=(10000, len(ds)))].mean(1)
                res["pairs"][jname][f"{r2}-{r1}@{st}"] = dict(n=len(ds), diff=round(float(ds.mean()), 4),
                                                             ci=[round(float(np.percentile(bss, 2.5)), 4), round(float(np.percentile(bss, 97.5)), 4)])
# judge agreement: Spearman over (run, sentence) cells present for both judges
cells = [(np.mean(per[("stock", r)][k]), np.mean(per[("J", r)][k])) for r in RECIPES if ("J", r) in per and ("stock", r) in per
         for k in per[("J", r)] if k in per[("stock", r)]]
if len(cells) > 10:
    x, y = map(np.array, zip(*cells)); rk = lambda v: np.argsort(np.argsort(v + 1e-9 * rng.random(len(v))))
    res["spearman_stock_vs_J"] = round(float(np.corrcoef(rk(x), rk(y))[0, 1]), 3)
(OUT / B22_OUT).write_text(json.dumps(res, indent=1) + "\n")
for jname in ("stock", "J", "J_valid"):
    print(f"\n== judge {jname}: mean per-clip WER (3-seed sentence means)")
    for r, v in res["recipes"].get(jname, {}).items():
        print(f"  {r:5s} " + "  ".join(f"{st} {v[st]['mean']:.3f} (n={v[st]['n']})" for st in ("h", "c", "B70") if st in v))
    for p, v in res["pairs"].get(jname, {}).items():
        print(f"  {p:10s} {v['diff']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}] n={v['n']}")
print("\nvalidity (devcrop valid / clips):", {r: f"{a}/{b}" for r, (a, b) in res["validity"].items()})
print("spearman stock vs J:", res.get("spearman_stock_vs_J"))

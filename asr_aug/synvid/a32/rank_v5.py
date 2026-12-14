"""PLAN 8.2 V5 replication and transfer test: readout. usr2 env, CPU. Written before any clip of this test was scored.
Same features, references, gap positions, sentence bootstrap, conditional ES / TOST and template bootstrap as rank.py (8.1a.5).
  A  V5 vs C4 on conf40 (sids c_*): rule 8.1b.5 on F1 + F2 per target, Holm over the 5 targets per factor; replication class.
  B  K3 vs zs2 on conf40: the same.
  C  V5-home / C4-home / C2 on 240 matched home items: template bootstrap of D differences vs T_home other fold and T_all,
     Holm over the 3 contrasts per target x factor.
  Descriptive: heldout30 + conf40 pooled V5 vs C4; mechanism medians; pass rates.
Inputs: a32/gen/{v5c_s*,k3c_s*,v5h_c*,c4h_c*}, a32/recrop/npz (failed originals, group v5t), a32/gen/items_home_map.jsonl.
Out: a32/v5test/{v5test.json, summary.md}."""
import collections, glob, json, os, re, sys, zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
from common import SV, A32, jl, F1, F2, F3, F6  # noqa: E402

O = A32 / "v5test"; O.mkdir(parents=True, exist_ok=True); GEN = A32 / "gen"; RC = A32 / "recrop/npz"
INS = json.load(open(A32 / "instr/instr.json")); THR = INS["thr"]; DECS = json.load(open(A32 / "s0/decisions.json"))
BETA = DECS["ema_beta"]; VALID = ["F1", "F2"]; NB = int(os.environ.get("A32_NBOOT", "1000"))
FACT = {"F1": F1, "F2": F2, "F3": F3, "F6": F6}; FACS = ("F1", "F2", "F3", "F6")
TARGETS = ["all", "mac", "home", "iph_ho", "conv_ho"]
RES = dict(settings=dict(thr=THR, ema_beta=BETA, nboot=NB, valid_factors=VALID))
L = ["# a32 V5 replication and transfer test (PLAN 8.2)", "", f"Valid factors {VALID} (8.1a.4); F3 / F6 descriptive.", ""]
_cache = {}


def feat(npz, words):
    if npz not in _cache:
        if not npz or not os.path.exists(npz): _cache[npz] = None
        else:
            try:  # a preempted devcrop shard can leave a truncated npz; count it as missing (reported in counts)
                with np.load(npz, allow_pickle=True) as z: d = C.features({k: z[k] for k in z.files}, words, THR, BETA)
            except Exception as e:
                print("unreadable npz", npz, e, flush=True); d = dict(bad="unreadable")
            _cache[npz] = None if "bad" in d else d
    return _cache[npz]


def mk(sid, words, npz, **kw):
    d = feat(npz, words)
    return None if d is None else {**d, **kw, "npz": npz, "sid": sid, "words": words}


# ------------------------------------------------------------------ references
T = collections.defaultdict(list)
for r in C.references():
    d = feat(r["npz"], r["words"])
    if d: T[r["src"]].append({**r, **d}); T["all"].append({**r, **d})
for s in ("all", "iph", "conv"): T[f"{s}_ho"] = [c for c in T[s] if not c.get("lora")]
T["home1"] = [c for c in T["home"] if c.get("fold") == 1]; T["home2"] = [c for c in T["home"] if c.get("fold") == 2]
T = dict(T); WT = {t: [C.SHARE[c["src"]] / sum(1 for x in T[t] if x["src"] == c["src"]) for c in T[t]] for t in ("all", "all_ho")}
TC = {(tn, k): (lambda t, w: (t, w, C.wsd(t, w) if len(t) > 1 else 0.0))(*C.col(T[tn], k, WT.get(tn)))
      for tn in T for k in F1 + F2 + F3 + F6}


def D(X, tn, fac):
    if not X: return np.nan
    v = []
    for k in FACT[fac]:
        x, _ = C.col(X, k); t, w, sd = TC[(tn, k)]
        if len(x) and len(t) and sd > 0: v.append(C.w1(x, t, None, w) / sd)
    return float(np.mean(v)) if v else np.nan


# ------------------------------------------------------------------ B70 runs (existing) and the new conf40 runs
WORDS = {x["sid"]: x["words"] for r in C.b70_runs() if r["recipe"] == "real" for x in jl(r["rows"])}


def run_sets(rundir, seed0, group, run, rows_path=None):
    rows = {x["sid"]: x for x in jl(rows_path)} if rows_path and os.path.exists(rows_path) else {}
    by = collections.defaultdict(dict)
    for c in jl(f"{rundir}/check.jsonl"): by[c["sid"]][int(c["seed"])] = bool(c["ok"])
    orig, passed = [], []
    for sid, a in by.items():
        if seed0 not in a or sid not in WORDS: continue
        if a[seed0]:
            npz = rows[sid]["npz_path"] if sid in rows and rows[sid].get("seed", seed0) == seed0 else f"{rundir}/npz/{sid}.npz"
            c = mk(sid, WORDS[sid], npz, seed=seed0, ok0=True)
            if c: orig.append(c); passed.append(c)
        else:
            c = mk(sid, WORDS[sid], str(RC / f"{group}__{run}__{sid}_s{seed0}.npz"), seed=seed0, ok0=False)
            if c: orig.append(c)
    return orig, passed


S = collections.defaultdict(lambda: dict(orig=[], passed=[]))
for r in C.b70_runs():
    if r["recipe"] in ("c4", "zs2"):
        o, p = run_sets(r["rundir"], r["seed"], "b70_" + r["recipe"], r["name"], r["rows"]); S[r["recipe"]]["orig"] += o; S[r["recipe"]]["passed"] += p
for d in sorted(glob.glob(str(SV / "a24/v/v5_s*"))):
    nm = os.path.basename(d); sd = int(nm.split("_s")[1]); o, p = run_sets(d, sd, "tb_v5", nm, f"{d}/g5/a/rows.jsonl")
    S["v5"]["orig"] += o; S["v5"]["passed"] += p
for rec in ("v5c", "k3c"):
    for d in sorted(glob.glob(str(GEN / f"{rec}_s*"))):
        nm = os.path.basename(d); sd = int(nm.split("_s")[1]); o, p = run_sets(d, sd, "v5t", nm, f"{d}/g5/a/rows.jsonl")
        S[rec]["orig"] += o; S[rec]["passed"] += p
S = dict(S)
conf = lambda cl: [c for c in cl if c["sid"].startswith("c_")]
src_of = lambda stem: "conv" if stem.startswith("real__") else "mac" if stem.startswith("s3") else "iph" if stem.startswith("v34") else "?"
REAL = [c for r in C.b70_runs() if r["recipe"] == "real" for x in jl(r["rows"]) for c in [mk(x["sid"], x["words"], x["npz_path"], seed=0,
        src=src_of(Path(x["npz_path"]).stem))] if c]
R0 = [c for c in REAL if c["src"] == "mac"]
RES["counts"] = {k: dict(orig=len(v["orig"]), orig_conf40=len(conf(v["orig"])), passed=len(v["passed"]),
                         pass_rate=len(v["passed"]) / max(len(v["orig"]), 1)) for k, v in S.items()} | \
                {"R0_conf40": len(conf(R0)), "R0_all": len(R0)}
L += ["## Counts and first-seed pass rates", "", "| set | original attempts (conf40) | passed-only | pass rate |", "|---|---|---|---|"]
L += [f"| {k} | {v['orig']} ({v['orig_conf40']}) | {v['passed']} | {v['pass_rate']:.2f} |" for k, v in RES["counts"].items() if isinstance(v, dict)]
L += ["", f"R0 (MacBook real takes) conf40 / all B70: {RES['counts']['R0_conf40']} / {RES['counts']['R0_all']}", ""]

# ------------------------------------------------------------------ conditional energy score
allA = np.concatenate([C.series(dict(np.load(c["npz"], allow_pickle=True)))["a"] for c in T["all"][:400]])
MU, SDA = float(allA.mean()), float(allA.std())


def psi(c):
    with np.load(c["npz"], allow_pickle=True) as z: a = C.series({k: z[k] for k in z.files})["a"]
    x = a[c["start"]:c["end"] + 1]
    return (np.interp(np.linspace(0, len(x) - 1, 64), np.arange(len(x)), x) - MU) / SDA


real_psi = {c["sid"]: psi(c) for c in REAL if "start" in c}


def es_by_sid(clips):
    G = collections.defaultdict(list)
    for c in clips:
        if "start" in c and c["sid"] in real_psi: G[c["sid"]].append(psi(c))
    out = {}
    for s, xs in G.items():
        y = real_psi[s]; m = len(xs); t1 = np.mean([np.linalg.norm(x - y) for x in xs])
        t2 = sum(np.linalg.norm(xs[i] - xs[j]) for i in range(m) for j in range(m) if i != j) / (2 * m * (m - 1)) if m > 1 else 0.0
        out[s] = t1 - t2
    return out


def tost(X, Y, nb, seed):
    ex, ey = es_by_sid(X), es_by_sid(Y); ss = sorted(set(ex) & set(ey)); rng = np.random.default_rng(seed)
    if len(ss) < 10: return dict(n=len(ss))
    d = np.array([ex[s] - ey[s] for s in ss]); e = np.array([ey[s] for s in ss])
    halves = [abs(e[p[:len(p) // 2]].mean() - e[p[len(p) // 2:]].mean()) for p in (rng.permutation(len(ss)) for _ in range(200))]
    delta = float(np.percentile(halves, 95)); bs = d[rng.integers(0, len(d), (nb, len(d)))].mean(1)
    lo, up = float(np.percentile(bs, 5)), float(np.percentile(bs, 95)); mdm = 2.49 * d.std(ddof=1) / np.sqrt(len(d))
    return dict(n=len(ss), mean_diff=float(d.mean()), ci90=[lo, up], margin=delta, min_detectable=float(mdm),
                x_noninferior=bool(up < delta), y_noninferior=bool(-lo < delta), resolved=bool(mdm <= delta))


def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for k, i in enumerate(o): run = max(run, min(1.0, (m - k) * ps[i])); adj[i] = run
    return adj


def contrast(X, Y, ZS, RR, nb, tag):
    """Gap positions p = (d - d0) / (d_far - d0), sentence bootstrap; X, Y, ZS, RR resampled together by sentence."""
    sids = sorted({c["sid"] for c in X} & {c["sid"] for c in Y}); out = {}
    grp = lambda cl: {s: [c for c in cl if c["sid"] == s] for s in sids}
    gx, gy, gz, gr = grp(X), grp(Y), grp(ZS), grp(RR)
    for tn in TARGETS:
        rng = np.random.default_rng(zlib.crc32(f"{tag}:{tn}".encode()))
        def dset(G, dr, fac):
            cl = [c for s in dr for c in G.get(s, [])]; seeds = sorted({c["seed"] for c in cl})
            return np.mean([D([c for c in cl if c["seed"] == sd], tn, fac) for sd in seeds]) if cl else np.nan
        def pos(dr, fac):
            d0, df = dset(gr, dr, fac), dset(gz, dr, fac)
            return (dset(gx, dr, fac) - d0) / (df - d0), (dset(gy, dr, fac) - d0) / (df - d0)
        draws = [list(rng.choice(sids, size=len(sids), replace=True)) for _ in range(nb)]
        for fac in FACS:
            px, py = pos(sids, fac); bs = np.array([a - b for a, b in (pos(dr, fac) for dr in draws) if np.isfinite(a) and np.isfinite(b)])
            out[f"{tn}:{fac}"] = dict(n=len(sids), p_x=float(px), p_y=float(py), diff=float(px - py),
                                      ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                      p_raw=float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))))
    for fac in FACS:  # Holm over the 5 targets per factor (8.2.3)
        adj = holm([out[f"{tn}:{fac}"]["p_raw"] for tn in TARGETS])
        for tn, a in zip(TARGETS, adj): out[f"{tn}:{fac}"]["p_holm"] = float(a)
    return out


def verdict(o, cd, tn, X, Y, valid=VALID):
    xw = sum(1 for f in valid if o[f"{tn}:{f}"]["ci"][1] < 0 and o[f"{tn}:{f}"]["p_holm"] < 0.05)
    yw = sum(1 for f in valid if o[f"{tn}:{f}"]["ci"][0] > 0 and o[f"{tn}:{f}"]["p_holm"] < 0.05)
    if xw and yw: return "mixed"
    if xw and all(o[f"{tn}:{f}"]["diff"] <= 0 for f in valid):
        return X if cd.get("x_noninferior") else f"{X} on factors; fails conditional"
    if yw and all(o[f"{tn}:{f}"]["diff"] >= 0 for f in valid):
        return Y if cd.get("y_noninferior") else f"{Y} on factors; fails conditional"
    return "none"


def arm(name, X, Y, title):
    res = {}
    for v, nb in (("orig", NB), ("passed", max(NB // 3, 200))):
        x, y = conf(S[X][v]), conf(S[Y][v]); o = contrast(x, y, conf(S["zs2"][v]), conf(R0), nb, f"{name}:{v}")
        cd = tost(x, y, NB, zlib.crc32(f"{name}:{v}:es".encode())); vd = {tn: verdict(o, cd, tn, X, Y) for tn in TARGETS}
        vd3 = {tn: verdict(o, cd, tn, X, Y, ["F1", "F2", "F3"]) for tn in TARGETS}  # post-hoc sensitivity, 8.1a.6
        res[v] = dict(contrast=o, conditional=cd, verdict=vd, verdict_f123_posthoc=vd3)
    vd = res["orig"]["verdict"]; nx = sum(1 for t in TARGETS if vd[t] == X); ny = sum(1 for t in TARGETS if vd[t] == Y)
    cls = ("not replicated" if ny or nx == 0 else "replicated" if (vd["all"] == X and nx >= 3) else "partial")
    res["class"] = dict(x_targets=nx, y_targets=ny, result=cls)
    L.extend([f"## {title}", "", f"**Result: {cls}** ({X} closer on {nx} of 5 targets, {Y} closer on {ny}; rule 8.2.3).", ""])
    for v in ("orig", "passed"):
        o, cd = res[v]["contrast"], res[v]["conditional"]
        L.extend([f"### {'All original attempts (primary)' if v == 'orig' else 'Passed-only'}", "",
                  "| target | " + " | ".join(f"{f} p_x / p_y, diff [95% CI] (Holm p)" for f in ("F1", "F2", "F3")) + " | F6 diff | verdict | F1+F2+F3 (post hoc) |",
                  "|---|---|---|---|---|---|---|"])
        for tn in TARGETS:
            cells = [f"{o[f'{tn}:{f}']['p_x']:.2f} / {o[f'{tn}:{f}']['p_y']:.2f}, {o[f'{tn}:{f}']['diff']:+.2f} "
                     f"[{o[f'{tn}:{f}']['ci'][0]:+.2f}, {o[f'{tn}:{f}']['ci'][1]:+.2f}] ({o[f'{tn}:{f}']['p_holm']:.3f})" for f in ("F1", "F2", "F3")]
            L.append(f"| {tn} | " + " | ".join(cells) + f" | {o[f'{tn}:F6']['diff']:+.2f} | {res[v]['verdict'][tn]} | {res[v]['verdict_f123_posthoc'][tn]} |")
        if "mean_diff" in cd:
            L.extend(["", f"Conditional ES ({X} - {Y}): n {cd['n']}, {cd['mean_diff']:+.3f} [90% {cd['ci90'][0]:+.3f}, {cd['ci90'][1]:+.3f}], "
                      f"margin {cd['margin']:.3f}, min. detectable {cd['min_detectable']:.3f}; {X} non-inferior {cd['x_noninferior']}, "
                      f"{Y} non-inferior {cd['y_noninferior']}.", ""])
    return res


RES["A"] = arm("A", "v5c", "c4", "Arm A (primary): V5 vs C4 on conf40")
RES["B"] = arm("B", "k3c", "zs2", "Arm B (mechanism): K3 vs zs2 on conf40")

# pooled heldout30 + conf40, descriptive point gap positions
pool_v5 = S["v5"]["orig"] + S["v5c"]["orig"]; pd = {}
for tn in TARGETS:
    for f in FACS:
        def gp(cl):
            seeds = sorted({c["seed"] for c in cl}); return np.mean([D([c for c in cl if c["seed"] == s] , tn, f) for s in seeds])
        d0 = D(R0, tn, f); df = gp(S["zs2"]["orig"])
        pd[f"{tn}:{f}"] = dict(v5=float((gp(pool_v5) - d0) / (df - d0)), c4=float((gp(S["c4"]["orig"]) - d0) / (df - d0)))
RES["pooled70"] = pd
L += ["## Pooled heldout30 + conf40 (descriptive; heldout30 selected the contrast)", "", "| target | " + " | ".join(f"{f} V5 / C4" for f in FACS) + " |",
      "|---" * 5 + "|"] + [f"| {tn} | " + " | ".join(f"{pd[f'{tn}:{f}']['v5']:.2f} / {pd[f'{tn}:{f}']['c4']:.2f}" for f in FACS) + " |" for tn in TARGETS] + [""]

# ------------------------------------------------------------------ arm C: home first frames
MAP = {r["sid"]: r for r in jl(GEN / "items_home_map.jsonl")}
ITEMS = {r["sid"]: r for j in range(4) for r in jl(GEN / f"items_home_c{j}/items.jsonl")}


def home_cell(prefix):
    out, n0 = {}, 0
    for d in sorted(glob.glob(str(GEN / f"{prefix}_c*"))):
        for c in jl(f"{d}/check.jsonl"):
            if int(c["seed"]) != 1 or c["sid"] not in MAP: continue
            n0 += 1; it = ITEMS[c["sid"]]
            npz = f"{d}/npz/{c['sid']}.npz" if c["ok"] else str(RC / f"v5t__{os.path.basename(d)}__{c['sid']}_s1.npz")
            x = mk(c["sid"], it["words"], npz, ok0=bool(c["ok"]), template=it["template"], fold=it["fold"])
            if x: out[c["sid"]] = x
    return out, n0


def c2_cell():
    out, n0 = {}, 0; want = {(m["src_gen"], m["src_sid"]): s for s, m in MAP.items()}
    for (g, ss), s in want.items():
        d = SV / "a27/x" / g
        for c in jl(d / "check.jsonl"):
            if c["sid"] != ss or int(c["seed"]) != 1: continue
            n0 += 1; it = ITEMS[s]
            npz = f"{d}/npz/{ss}.npz" if c["ok"] else str(RC / f"C2__{g}__{ss}_s1.npz")
            x = mk(s, it["words"], npz, ok0=bool(c["ok"]), template=it["template"], fold=it["fold"])
            if x: out[s] = x
    return out, n0


HC = {}
for nm, fn in (("v5h", lambda: home_cell("v5h")), ("c4h", lambda: home_cell("c4h")), ("C2", c2_cell)):
    HC[nm], n0 = fn(); RES.setdefault("C_counts", {})[nm] = dict(attempts=n0, with_features=len(HC[nm]),
                                                                 pass_rate=sum(c["ok0"] for c in HC[nm].values()) / max(len(HC[nm]), 1))


def home_other_fold(cl, fac):
    v = [D([c for c in cl if c.get("fold") == f], "home2" if f == 1 else "home1", fac) for f in (1, 2) if any(c.get("fold") == f for c in cl)]
    return float(np.mean(v)) if v else np.nan


def tboot(A, B, tfun, nb, seed):
    keys = sorted(set(A) & set(B)); tpl = collections.defaultdict(list)
    for k in keys: tpl[A[k]["template"]].append(k)
    tk = sorted(tpl); rng = np.random.default_rng(seed); draws = [[k for t in rng.choice(tk, size=len(tk), replace=True) for k in tpl[t]] for _ in range(nb)]
    out = {}
    for fac in FACS:
        f = lambda ks: tfun([A[k] for k in ks], fac) - tfun([B[k] for k in ks], fac)
        bs = np.array([f(ks) for ks in draws])
        out[fac] = dict(n=len(keys), templates=len(tk), diff=float(f(keys)), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                        p_raw=float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))))
    return out


CC = [("v5h", "C2"), ("v5h", "c4h"), ("c4h", "C2")]; tf = {"home_other_fold": home_other_fold, "all": lambda cl, fac: D(cl, "all", fac)}
RC_ = {}
for variant in ("orig", "passed"):
    sel = (lambda d: d) if variant == "orig" else (lambda d: {k: v for k, v in d.items() if v["ok0"]})
    for tn, fn in tf.items():
        o = {f"{x}-{y}": tboot(sel(HC[x]), sel(HC[y]), fn, max(NB // 2, 300), zlib.crc32(f"C:{variant}:{tn}:{x}:{y}".encode())) for x, y in CC}
        for fac in FACS:
            adj = holm([o[f"{x}-{y}"][fac]["p_raw"] for x, y in CC])
            for (x, y), a in zip(CC, adj): o[f"{x}-{y}"][fac]["p_holm"] = float(a)
        for x, y in CC:
            r = o[f"{x}-{y}"]; f1, f2 = r["F1"], r["F2"]
            sig2 = f2["p_holm"] < 0.05; sig1 = f1["p_holm"] < 0.05
            r["verdict"] = (f"{x} closer" if sig2 and f2["ci"][1] < 0 and not (sig1 and f1["ci"][0] > 0) else
                            f"{y} closer" if sig2 and f2["ci"][0] > 0 and not (sig1 and f1["ci"][1] < 0) else
                            "mixed" if sig2 and sig1 and np.sign(f1["diff"]) != np.sign(f2["diff"]) else
                            f"{x} closer (F1 only)" if sig1 and f1["ci"][1] < 0 else f"{y} closer (F1 only)" if sig1 and f1["ci"][0] > 0 else "none")
        RC_[f"{variant}:{tn}"] = o
RES["C"] = RC_
L += ["## Arm C (transfer): 240 home-frame items, D difference (negative = first cell closer), template bootstrap, Holm over 3", "",
      "Cells: " + "; ".join(f"{k} {v['with_features']}/{v['attempts']} with features, pass rate {v['pass_rate']:.2f}" for k, v in RES["C_counts"].items()), "",
      "| variant | target | contrast | n / templates | F1 diff [95% CI] (Holm p) | F2 diff [95% CI] (Holm p) | F3 diff | F6 diff | verdict |",
      "|---|---|---|---|---|---|---|---|---|"]
for k, o in RC_.items():
    v, tn = k.split(":")
    for x, y in CC:
        r = o[f"{x}-{y}"]
        L.append(f"| {v} | {tn} | {x} - {y} | {r['F1']['n']} / {r['F1']['templates']} | "
                 + " | ".join(f"{r[f]['diff']:+.3f} [{r[f]['ci'][0]:+.3f}, {r[f]['ci'][1]:+.3f}] ({r[f]['p_holm']:.3f})" for f in ("F1", "F2"))
                 + f" | {r['F3']['diff']:+.3f} | {r['F6']['diff']:+.3f} | {r['verdict']} |")
L += [""]

# ------------------------------------------------------------------ mechanism (descriptive medians, original attempts)
MK = ("frames", "lead", "tail", "active", "spw", "open_p95", "speed_act", "sharp", "mouth_px")
med = lambda cl, k: float(np.nanmedian([c.get(k, np.nan) for c in cl])) if cl else np.nan
mech = {"real conf40": {k: med(conf(REAL), k) for k in MK}, "real B70": {k: med(REAL, k) for k in MK},
        "T_home": {k: med(T["home"], k) for k in MK}}
for nm in ("c4", "v5c", "zs2", "k3c"): mech[f"{nm} conf40"] = {k: med(conf(S[nm]["orig"]), k) for k in MK}
mech["v5 heldout30"] = {k: med(S["v5"]["orig"], k) for k in MK}
for nm in ("C2", "c4h", "v5h"): mech[f"{nm} home240"] = {k: med(list(HC[nm].values()), k) for k in MK}
RES["mechanism"] = mech
L += ["## Mechanism (medians, original attempts; frames at 25 fps)", "", "| set | " + " | ".join(MK) + " |", "|---" * (len(MK) + 1) + "|"]
L += [f"| {k} | " + " | ".join(f"{v[m]:.3g}" for m in MK) + " |" for k, v in mech.items()] + [""]

json.dump(RES, open(O / "v5test.json", "w"), indent=1, default=float)
(O / "summary.md").write_text("\n".join(L) + "\n"); print("\n".join(L))

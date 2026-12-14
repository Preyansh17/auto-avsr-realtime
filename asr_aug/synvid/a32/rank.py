"""PLAN 8.1b phase B: re-evaluation of the clips already on disk (master doc priorities 2-7). usr2 env, CPU.
Needs a32/instr/instr.json (threshold, factor validity), a32/s0/decisions.json (EMA beta), a32/recrop/npz (failed originals,
LoRA clips). No WER anywhere.
  P2-P4  B70 contrasts (8.1.5): c4-v7, s8cx-c4, v5-c4 (h30), es06-c4 (h30), k1a-zs2. Gap position p = (d - d0) / (d_far - d0) per
         primary factor and target; sentence bootstrap (X, Y, R0, zs2 together); Holm over the 5 contrasts per target x factor;
         conditional energy score with TOST non-inferiority (split-half margin); rule 8.1b.5. All original attempts (primary,
         8.1b.9) and passed-only. Descriptive gap positions for every B70 recipe.
  P3     C2 (S8b) vs C2X (S8c) pools on matched original attempts, vs T_home of the other day fold and T_all; template bootstrap.
  P5     LoRA training clips (S8b, S8c) vs their own source clips: paired timing / framing shifts.
  P6     hh (home camera motion) vs C2, same ids: F6 vs T_home other fold; primary factors must stay within the floor.
  P7     audio-check bias: rejected vs accepted original attempts per pool, permutation test.
Out: a32/rank/rank.json + summary.md."""
import collections, glob, json, os, re, sys, zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
from common import SV, A32, jl, N, FPS, F1, F2, F3, F6  # noqa: E402

O = A32 / "rank"; O.mkdir(parents=True, exist_ok=True)
INS = json.load(open(A32 / "instr/instr.json")); THR = INS["thr"]; BETA = json.load(open(A32 / "s0/decisions.json"))["ema_beta"]
NB = int(os.environ.get("A32_NBOOT", "1000")); NB2 = max(NB // 3, 200)
DECS = json.load(open(A32 / "s0/decisions.json"))
VALID = DECS.get("valid_factors") or [f for f in ("F1", "F2", "F3") if INS["verdict"][f]["valid"]]  # 8.1a.4 override
COND_OK = all(v for v in INS["verdict"]["conditional"].values()) if INS["verdict"]["conditional"] else False
FACT = {"F1": F1, "F2": F2, "F3": F3, "F6": F6}; RC = Path(A32 / "recrop/npz")
RES = dict(settings=dict(thr=THR, ema_beta=BETA, nboot=NB, valid_factors=VALID, conditional_valid=COND_OK,
                         f3_provisional=True)); L = ["# a32 phase B re-evaluation (PLAN 8.1b, 8.1a)", "",
     f"Valid primary factors from phase A: {VALID or 'none'} (F3 provisional until the manual detector check). Conditional measure valid: {COND_OK}.", ""]
_cache = {}


def feat(npz, words):
    if npz not in _cache:
        if not npz or not os.path.exists(npz): _cache[npz] = None
        else:
            with np.load(npz, allow_pickle=True) as z: d = C.features({k: z[k] for k in z.files}, words, THR, BETA)
            _cache[npz] = None if "bad" in d else d
    return _cache[npz]


def mk(row, npz, **kw):
    d = feat(npz, row["words"])
    return None if d is None else {**d, **kw, "npz": npz, "sid": row["sid"], "words": row["words"]}


# ------------------------------------------------------------------ references (as instr.py)
refs = C.references(); T = collections.defaultdict(list)
for r in refs:
    d = feat(r["npz"], r["words"])
    if d: T[r["src"]].append({**r, **d}); T["all"].append({**r, **d})
for s in ("all", "iph", "conv"): T[f"{s}_ho"] = [c for c in T[s] if not c.get("lora")]
T["home1"] = [c for c in T["home"] if c.get("fold") == 1]; T["home2"] = [c for c in T["home"] if c.get("fold") == 2]
WT = {t: [C.SHARE[c["src"]] / sum(1 for x in T[t] if x["src"] == c["src"]) for c in T[t]] for t in ("all", "all_ho")}
TARGETS = ["all", "mac", "home", "iph_ho", "conv_ho"]  # ranking targets (8.1b.1, 8.1a.2)
T = dict(T)


TC = {}
for tn in list(T):
    for k in F1 + F2 + F3 + F6:
        t, w = C.col(T[tn], k, WT.get(tn)); TC[(tn, k)] = (t, w, C.wsd(t, w) if len(t) > 1 else 0.0)


def D(X, tn, fac):
    """= C.factor_dist(X, T[tn], ...) with the reference columns precomputed."""
    if not X: return np.nan
    v = []
    for k in FACT[fac]:
        x, _ = C.col(X, k); t, w, sd = TC[(tn, k)]
        if len(x) and len(t) and sd > 0: v.append(C.w1(x, t, None, w) / sd)
    return float(np.mean(v)) if v else np.nan


# ------------------------------------------------------------------ B70 sets: original attempts and passed-only
def by_sid_checks(rundir):
    by = collections.defaultdict(dict)
    for c in jl(f"{rundir}/check.jsonl"): by[c["sid"]][int(c["seed"])] = bool(c["ok"])
    return by


def run_sets(rows_path, rundir, seed0, group, run):
    rows = {x["sid"]: x for x in jl(rows_path)}; ck = by_sid_checks(rundir); orig, passed = [], []
    for sid, a in ck.items():
        if seed0 not in a or sid not in WORDS: continue
        row = rows.get(sid) or dict(sid=sid, words=WORDS[sid])
        if a[seed0] and row.get("seed", seed0) == seed0:
            c = mk(row, row["npz_path"], seed=seed0, ok0=True)
            if c: orig.append(c); passed.append(c)
        else:
            c = mk(row, str(RC / f"{group}__{run}__{sid}_s{seed0}.npz"), seed=seed0, ok0=False)
            if c: orig.append(c)
    return orig, passed


WORDS = {x["sid"]: x["words"] for r in C.b70_runs() if r["recipe"] == "real" for x in jl(r["rows"])}
B70 = collections.defaultdict(lambda: dict(orig=[], passed=[]))
for r in C.b70_runs():
    if r["recipe"] == "real": continue
    o, p = run_sets(r["rows"], r["rundir"], r["seed"], "b70_" + r["recipe"], r["name"])
    B70[r["recipe"]]["orig"] += o; B70[r["recipe"]]["passed"] += p
for d in sorted(glob.glob(str(SV / "a24/v/*")) + glob.glob(str(SV / "a24/k/*"))):
    nm = os.path.basename(d)
    if not re.match(r"^(v5|es06|es10)_s\d+$|^k3", nm): continue
    m = re.search(r"_s(\d+)$", nm); sd = int(m.group(1)) if m else 1; rec = nm.split("_")[0]
    o, p = run_sets(f"{d}/g5/a/rows.jsonl", d, sd, "tb_" + rec, nm)
    B70[rec]["orig"] += o; B70[rec]["passed"] += p
B70 = dict(B70)
src_of = lambda stem: "conv" if stem.startswith("real__") else "mac" if stem.startswith("s3") else "iph" if stem.startswith("v34") else "?"
R0 = [c for r in C.b70_runs() if r["recipe"] == "real" for x in jl(r["rows"])
      if src_of(Path(x["npz_path"]).stem) == "mac" for c in [mk(x, x["npz_path"], seed=0)] if c]
RES["counts"] = {k: dict(orig=len(v["orig"]), passed=len(v["passed"])) for k, v in B70.items()} | {"R0": len(R0)}
L += ["## Counts (checklist item 6)", "", "| recipe | original attempts with features | passed-only |", "|---|---|---|"]
L += [f"| {k} | {v['orig']} | {v['passed']} |" for k, v in RES["counts"].items() if k != "R0"] + ["", f"R0 (B70 real, MacBook): {len(R0)}", ""]


# ------------------------------------------------------------------ conditional energy score
allA = np.concatenate([C.series(dict(np.load(c["npz"], allow_pickle=True)))["a"] for c in T["all"][:400]])
MU, SDA = float(allA.mean()), float(allA.std())


def psi(c):
    with np.load(c["npz"], allow_pickle=True) as z: a = C.series({k: z[k] for k in z.files})["a"]
    x = a[c["start"]:c["end"] + 1]
    return (np.interp(np.linspace(0, len(x) - 1, 64), np.arange(len(x)), x) - MU) / SDA


real_psi = {c["sid"]: psi(c) for r in C.b70_runs() if r["recipe"] == "real" for x in jl(r["rows"])
            for c in [mk(x, x["npz_path"])] if c and "start" in c}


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


# ------------------------------------------------------------------ contrasts with sentence bootstrap
CONTRASTS = [("c4", "v7", "b70"), ("s8cx", "c4", "b70"), ("v5", "c4", "h30"), ("es06", "c4", "h30"), ("k1a", "zs2", "b70")]
rng0 = np.random.default_rng(20261213)


def boot_target(args):
    tn, variant, nb = args; rng = np.random.default_rng(zlib.crc32(f"{tn}:{variant}".encode()))
    out = {}
    for X, Y, scope in CONTRASTS:
        keep = (lambda s: s.startswith("a_")) if scope == "h30" else (lambda s: True)
        sx = [c for c in B70[X][variant] if keep(c["sid"])]; sy = [c for c in B70[Y][variant] if keep(c["sid"])]
        zs = [c for c in B70["zs2"][variant] if keep(c["sid"])]; r0 = [c for c in R0 if keep(c["sid"])]
        sids = sorted({c["sid"] for c in sx} & {c["sid"] for c in sy})
        grp = lambda S: {s: [c for c in S if c["sid"] == s] for s in sids}
        gx, gy, gz, gr = grp(sx), grp(sy), grp(zs), grp(r0)
        def dset(G, dr, fac):
            cl = [c for s in dr for c in G.get(s, [])]
            seeds = sorted({c["seed"] for c in cl})
            return np.mean([D([c for c in cl if c["seed"] == sd], tn, fac) for sd in seeds]) if cl else np.nan
        for fac in ("F1", "F2", "F3", "F6"):
            def pos(dr):
                d0, df = dset(gr, dr, fac), dset(gz, dr, fac)
                return (dset(gx, dr, fac) - d0) / (df - d0), (dset(gy, dr, fac) - d0) / (df - d0), d0, df
            px, py, d0, df = pos(sids)
            bs = []
            for _ in range(nb):
                dr = list(rng.choice(sids, size=len(sids), replace=True)); a, b, _, _ = pos(dr)
                if np.isfinite(a) and np.isfinite(b): bs.append(a - b)
            bs = np.array(bs)
            out[f"{X}-{Y}:{fac}"] = dict(n=len(sids), p_x=px, p_y=py, d0=d0, d_far=df, diff=px - py,
                                         ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))] if len(bs) else [np.nan, np.nan],
                                         p_raw=float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))) if len(bs) else np.nan)
    return tn, variant, out


def holm(ps):
    o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for k, i in enumerate(o): run = max(run, min(1.0, (m - k) * ps[i])); adj[i] = run
    return adj


jobs = [(tn, "orig", NB) for tn in TARGETS] + [(tn, "passed", NB2) for tn in TARGETS]
with Pool(min(8, len(jobs))) as P: boot = {(tn, v): o for tn, v, o in P.map(boot_target, jobs)}
for (tn, v), o in boot.items():
    for fac in ("F1", "F2", "F3", "F6"):
        keys = [f"{X}-{Y}:{fac}" for X, Y, _ in CONTRASTS]; adj = holm(np.array([o[k]["p_raw"] for k in keys]))
        for k, a in zip(keys, adj): o[k]["p_holm"] = float(a)

# conditional: ES non-inferiority (TOST, split-half margin), per contrast
cond = {}
for variant in ("orig", "passed"):
    ES = {rec: es_by_sid(B70[rec][variant]) for rec in {x for c in CONTRASTS for x in c[:2]}}
    for X, Y, scope in CONTRASTS:
        ss = sorted(s for s in ES[X] if s in ES[Y] and (scope == "b70" or s.startswith("a_")))
        if len(ss) < 10: continue
        d = np.array([ES[X][s] - ES[Y][s] for s in ss]); ey = np.array([ES[Y][s] for s in ss])
        halves = [np.abs(ey[p[:len(p) // 2]].mean() - ey[p[len(p) // 2:]].mean()) for p in (rng0.permutation(len(ss)) for _ in range(200))]
        delta = float(np.percentile(halves, 95)); bs = d[rng0.integers(0, len(d), (NB, len(d)))].mean(1)
        up = float(np.percentile(bs, 95)); lo = float(np.percentile(bs, 5)); mdm = 2.49 * d.std(ddof=1) / np.sqrt(len(d))
        cond[f"{variant}:{X}-{Y}"] = dict(n=len(ss), mean_diff=float(d.mean()), ci90=[lo, up], margin=delta, min_detectable=float(mdm),
                                          x_noninferior=bool(up < delta), y_noninferior=bool(-lo < delta), resolved=bool(mdm <= delta))
RES["contrasts"] = {f"{tn}:{v}": o for (tn, v), o in boot.items()}; RES["conditional"] = cond


def verdict(tn, v, X, Y, VALID=VALID):
    o = boot[(tn, v)]; xw = yw = 0
    for fac in VALID:
        r = o[f"{X}-{Y}:{fac}"]
        if r["ci"][1] < 0 and r["p_holm"] < 0.05: xw += 1
        if r["ci"][0] > 0 and r["p_holm"] < 0.05: yw += 1
    cd = cond.get(f"{v}:{X}-{Y}", {})
    if not VALID: return "no valid factor"
    if xw and not yw and all(o[f"{X}-{Y}:{f}"]["diff"] <= 0 for f in VALID):
        if not COND_OK: return f"{X} closer (marginal only)"
        return f"{X} closer" if cd.get("x_noninferior") and cd.get("resolved") else f"{X} closer on factors; conditional not resolved"
    if yw and not xw and all(o[f"{X}-{Y}:{f}"]["diff"] >= 0 for f in VALID):
        if not COND_OK: return f"{Y} closer (marginal only)"
        return f"{Y} closer" if cd.get("y_noninferior") and cd.get("resolved") else f"{Y} closer on factors; conditional not resolved"
    return "mixed" if (xw and yw) else "no resolved difference"


L += ["## B70 contrasts (8.1.5; gap position p: 0 = real floor R0, 1 = zs2; negative diff = first recipe closer)", ""]
for v in ("orig", "passed"):
    L += [f"### {'All original attempts (primary, 8.1b.9)' if v == 'orig' else 'Passed-only'}", "",
          "| target | contrast | " + " | ".join(f"{f} p_x / p_y, diff [95% CI] (Holm p)" for f in ("F1", "F2", "F3")) + " | F6 diff (support) | verdict | F1-only |",
          "|---|---|---|---|---|---|---|---|"]
    for tn in TARGETS:
        o = boot[(tn, v)]
        for X, Y, _ in CONTRASTS:
            cells = []
            for f in ("F1", "F2", "F3"):
                r = o[f"{X}-{Y}:{f}"]
                cells.append(f"{r['p_x']:.2f} / {r['p_y']:.2f}, {r['diff']:+.2f} [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}] ({r['p_holm']:.3f})")
            r6 = o[f"{X}-{Y}:F6"]
            L.append(f"| {tn} | {X} - {Y} | " + " | ".join(cells) + f" | {r6['diff']:+.2f} | {verdict(tn, v, X, Y)} | {verdict(tn, v, X, Y, ['F1'])} |")
    L += [""]
L += ["### Conditional energy score (8.1b.7; TOST non-inferiority, margin = 95th pct of split-half differences, 8.1b.10)", "",
      "| variant | contrast | n | mean ES diff (X - Y) [90% CI] | margin | min. detectable | X non-inferior | Y non-inferior | resolved |", "|---" * 9 + "|"]
L += [f"| {k.split(':')[0]} | {k.split(':')[1]} | {d['n']} | {d['mean_diff']:+.3f} [{d['ci90'][0]:+.3f}, {d['ci90'][1]:+.3f}] | {d['margin']:.3f} | "
      f"{d['min_detectable']:.3f} | {d['x_noninferior']} | {d['y_noninferior']} | {d['resolved']} |" for k, d in cond.items()] + [""]

# descriptive gap positions, every recipe (original attempts)
desc = {}
for rec, s in B70.items():
    if rec in ("zs2",): continue
    for tn in TARGETS:
        for fac in ("F1", "F2", "F3", "F6"):
            sc = (lambda c: c["sid"].startswith("a_")) if rec in ("v5", "es06", "es10", "k3") else (lambda c: True)
            seeds = sorted({c["seed"] for c in s["orig"]}); dx = np.mean([D([c for c in s["orig"] if c["seed"] == sd and sc(c)], tn, fac) for sd in seeds])
            d0 = D([c for c in R0 if sc(c)], tn, fac); zz = B70["zs2"]["orig"]
            df = np.mean([D([c for c in zz if c["seed"] == sd and sc(c)], tn, fac) for sd in (1, 3, 5)])
            desc[f"{rec}:{tn}:{fac}"] = float((dx - d0) / (df - d0))
RES["gap_positions"] = desc
L += ["## Gap positions, every recipe (original attempts; descriptive, no CI; h30-only recipes on heldout30)", "",
      "| recipe | " + " | ".join(f"{tn} F1/F2/F3/F6" for tn in TARGETS) + " |", "|---" * (len(TARGETS) + 1) + "|"]
for rec in B70:
    if rec == "zs2": continue
    L.append(f"| {rec} | " + " | ".join("/".join(f"{desc[f'{rec}:{tn}:{f}']:.2f}" for f in ("F1", "F2", "F3", "F6")) for tn in TARGETS) + " |")
L += [""]


# ------------------------------------------------------------------ pools: P3 (C2 vs C2X), P6 (hh vs C2), P7 (audio bias)
def pool_clips(pat, group):
    items, out = {}, {}
    for d in sorted(glob.glob(str(SV / pat))):
        st = json.load(open(f"{d}/settings.json")); it = {x["sid"]: x for x in jl(f"{st['items']}/items.jsonl")}
        for c in jl(f"{d}/check.jsonl"):
            if int(c["seed"]) != 1: continue
            x = it.get(c["sid"]);
            if not x: continue
            npz = f"{d}/npz/{c['sid']}.npz" if c["ok"] else str(RC / f"{group}__{os.path.basename(d)}__{c['sid']}_s1.npz")
            f = mk(dict(sid=c["sid"], words=x["words"]), npz, ok0=bool(c["ok"]), template=x.get("template"), fold=x.get("fold"))
            if f: out[(os.path.basename(d), c["sid"])] = f
    return out


PC = {g: pool_clips(p, g) for g, p in {"x1200_v7": "a22/x/gen_v7_c*", "C2": "a27/x/gen_F*_c*", "C2X": "a31/c2x/x/gen_F*_c*"}.items()}
RES["pool_counts"] = {g: dict(n=len(v), ok0=sum(1 for c in v.values() if c["ok0"])) for g, v in PC.items()}


def tboot(A, B, tfun, facs, nb):
    """D(A) - D(B) under target function tfun(clips, fac); template-cluster bootstrap (A, B share keys)."""
    keys = sorted(set(A) & set(B)); tpl = collections.defaultdict(list)
    for k in keys: tpl[A[k].get("template") or k].append(k)
    tk = list(tpl); rng = np.random.default_rng(7); out = {}
    for fac in facs:
        f = lambda ks: tfun([A[k] for k in ks], fac) - tfun([B[k] for k in ks], fac)
        est = f(keys); bs = []
        for _ in range(nb):
            ks = [k for t in rng.choice(tk, size=len(tk), replace=True) for k in tpl[t]]; bs.append(f(ks))
        out[fac] = dict(n=len(keys), templates=len(tk), diff=float(est), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
    return out


def home_other_fold(cl, fac):  # day-fold rule: pool clips with fold-f first frames vs T_home of the other fold
    v = [D([c for c in cl if c.get("fold") == f], "home2" if f == 1 else "home1", fac) for f in (1, 2) if any(c.get("fold") == f for c in cl)]
    return float(np.mean(v)) if v else np.nan


p3 = {"home_other_fold": tboot(PC["C2"], PC["C2X"], home_other_fold, ("F1", "F2", "F3", "F6"), NB2),
      "all": tboot(PC["C2"], PC["C2X"], lambda cl, fac: D(cl, "all", fac), ("F1", "F2", "F3", "F6"), NB2)}
p3_passed = tboot({k: v for k, v in PC["C2"].items() if v["ok0"]}, {k: v for k, v in PC["C2X"].items() if v["ok0"]}, home_other_fold, ("F1", "F2", "F3", "F6"), NB2)
RES["P3"] = dict(orig=p3, passed_home=p3_passed)
L += ["## P3: C2 (S8b LoRA) - C2X (S8c LoRA), matched original attempts (D difference; negative = C2 closer)", "",
      "| target | factor | n / templates | D(C2) - D(C2X) [95% CI] |", "|---|---|---|---|"]
for tn, o in p3.items():
    L += [f"| {tn} | {f} | {r['n']} / {r['templates']} | {r['diff']:+.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}] |" for f, r in o.items()]
L += [f"| home_other_fold, passed-only | {f} | {r['n']} | {r['diff']:+.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}] |" for f, r in p3_passed.items()] + [""]

# P6: hh vs C2 (passed clips, same ids)
hh = {}  # sids repeat across the two folds: key by (fold, sid)
for f in (1, 2):
    for x in jl(SV / f"a25/man/x1200_v7h{f}_hh.jsonl"):
        hh[(f, x["id"])] = x["video_path"]
c2_by_sid = {(int(re.search(r"_F(\d)_", k[0]).group(1)), k[1]): (k, v) for k, v in PC["C2"].items() if v["ok0"]}
H, Cc = {}, {}
for fk, npz in hh.items():
    if fk in c2_by_sid:
        k, c = c2_by_sid[fk]; h = mk(dict(sid=fk[1], words=c["words"]), npz, template=c.get("template"), fold=c.get("fold"))
        if h: H[k] = h; Cc[k] = c
p6 = tboot(H, Cc, home_other_fold, ("F6", "F1", "F2", "F3"), NB2)
RES["P6"] = p6
fl = INS["floors"]
L += ["## P6: hh (home camera motion transferred) - C2, same clips, vs T_home other fold (negative = hh closer)", ""] + \
     [f"- {f}: n {r['n']}, {r['diff']:+.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]" for f, r in p6.items()] + \
     ["  Pass (supporting): F6 CI below 0; F1-F3 |diff| below the T_home split-half width (" +
      ", ".join("%s %.3f" % (f, fl["home:" + f]["sh_hi"] - fl["home:" + f]["sh_lo"]) for f in ("F1", "F2", "F3")) + ").", ""]

# P7: rejected vs accepted original attempts per pool; permutation test of D(rejected, accepted)
p7 = {}
for g, cl in PC.items():
    acc = [c for c in cl.values() if c["ok0"]]; rej = [c for c in cl.values() if not c["ok0"]]
    if len(rej) < 10: continue
    allc = acc + rej; rng = np.random.default_rng(11)
    for fac in ("F1", "F2", "F3"):
        obs = C.factor_dist(rej, acc, FACT[fac])[0]; null = []
        for _ in range(200):
            p = rng.permutation(len(allc)); r_, a_ = [allc[i] for i in p[:len(rej)]], [allc[i] for i in p[len(rej):]]
            null.append(C.factor_dist(r_, a_, FACT[fac])[0])
        p7[f"{g}:{fac}"] = dict(n_rej=len(rej), n_acc=len(acc), D=obs, null95=float(np.percentile(null, 95)), p=float((np.array(null) >= obs).mean()))
    p7[f"{g}:words"] = dict(rej_med=float(np.median([c["words"] for c in rej])), acc_med=float(np.median([c["words"] for c in acc])))
RES["P7"] = p7
L += ["## P7: audio-check bias, rejected vs accepted original attempts (permutation, 200)", "", "| pool | factor | rejected / accepted | D | null 95 % | p |", "|---|---|---|---|---|---|"]
L += [f"| {k.split(':')[0]} | {k.split(':')[1]} | {d['n_rej']} / {d['n_acc']} | {d['D']:.3f} | {d['null95']:.3f} | {d['p']:.3f} |" for k, d in p7.items() if "D" in d]
L += ["", "Median words rejected / accepted: " + "; ".join(f"{k.split(':')[0]} {d['rej_med']:.0f} / {d['acc_med']:.0f}" for k, d in p7.items() if "rej_med" in d), ""]

# P5: LoRA training clips vs their own source clips
lm = jl(A32 / "recrop/lora_map.jsonl"); p5 = {}
pool = {r["id"]: r for r in jl(SV / "t2m2/pool/pool.jsonl")}
for g in ("lora_s8b", "lora_s8c"):
    pairs = []
    for r in lm:
        if r["group"] != g: continue
        sid = r["src_id"]; src = SV / f"t2m2/crops/npz/{sid}.npz"; t = pool.get(sid, {}).get("transcript")
        if not t or not src.exists(): continue
        w = max(len(N(t).split()), 1); a = feat(str(RC / f"{r['id']}.npz"), w); b = feat(str(src), w)
        if a and b: pairs.append((a, b))
    if not pairs: continue
    o = {}
    for k in ("lead", "tail", "active", "spw", "len_pw", "mouth_frac", "open_p95", "speed_act", "sharp", "mouth_px"):
        d = np.array([a.get(k, np.nan) - b.get(k, np.nan) for a, b in pairs], float); d = d[np.isfinite(d)]
        if len(d):
            bs = d[np.random.default_rng(5).integers(0, len(d), (2000, len(d)))].mean(1)
            o[k] = dict(n=len(d), median_src=float(np.nanmedian([b.get(k, np.nan) for a, b in pairs])), mean_diff=float(d.mean()),
                        ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
    p5[g] = o
RES["P5"] = p5
L += ["## P5: LoRA training clip minus its own source clip (paired; what the generator was taught)", ""]
for g, o in p5.items():
    L += [f"### {g}", "", "| feature | n | source median | mean shift [95% CI] |", "|---|---|---|---|"]
    L += [f"| {k} | {d['n']} | {d['median_src']:.3f} | {d['mean_diff']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}] |" for k, d in o.items()] + [""]

json.dump(RES, open(O / "rank.json", "w"), indent=1, default=float)
(O / "summary.md").write_text("\n".join(L) + "\n"); print("\n".join(L))

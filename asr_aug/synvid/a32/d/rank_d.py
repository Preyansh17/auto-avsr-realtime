"""PLAN 8.4 phase D readout (primary rule 8.4.4, secondary 8.4.5). usr2 env, CPU. Written 2026-12-14 before any phase D clip
was scored. Features, references, conditional ES and TOST are the 8.2 / rank_v5.py ones.

Primary target T_mac' = MacBook references minus B70 and D70 texts; R0_D = the 70 real takes (t2m2 devcrop npz of the chosen clips).
For each arm X in {v5d, s8d, s8dv, s8de} vs c4d, all original attempts (failed ones from the dph re-crop), paired sentence bootstrap
(arms, c4d and R0_D resampled together by sentence), D per seed then averaged over seeds:
  1 timing   r = (D_F3(X) - d0) / (D_F3(c4d) - d0) <= 0.5 and D_F3(X) - D_F3(c4d) < 0, one-sided Holm p < 0.05 over the 4 arms
  2 F2 and 3 F1 non-inferior: 90 % CI upper of D(X) - D(c4d) < m (95th pct of |D(H1) - D(H2)| over 200 sentence-disjoint pairs of
    real T_mac' halves of n = 70, each against the rest)
  4 conditional ES non-inferior (TOST, 8.1b.10)
Secondary: F3s (lead / active / tail / spw, no clip length); attribution s8d-c4d, s8dv-v5d, s8de-s8d per timing feature; F1 + F2
direction rule on T_all / T_iph_ho / T_conv_ho / T_home (F3 descriptive); passed-only; mechanism medians; pass rates.
D_DRY=1: code check on existing clips (c4d = C4 conf40 a24/conf/c4_s*, v5d = V5 conf40 a32/gen/v5c_s*, items a24/conf/gate,
R0 from a24/conf/g4); output a32/d/readout_dry. Out: a32/d/readout/{d.json, summary.md}."""
import collections, glob, json, os, sys, zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common as C  # noqa: E402
from common import SV, A32, jl, F1, F2, F3, F6  # noqa: E402

DRY = os.environ.get("D_DRY") == "1"
DD = A32 / "d"; GEN = DD / "gen"; RC = A32 / "recrop/npz"; O = DD / ("readout_dry" if DRY else "readout"); O.mkdir(parents=True, exist_ok=True)
GATE, G4 = (SV / "a24/conf/gate", SV / "a24/conf/g4/a") if DRY else (DD / "gate", DD / "g4/a")
INS = json.load(open(A32 / "instr/instr.json")); THR = INS["thr"]; BETA = json.load(open(A32 / "s0/decisions.json"))["ema_beta"]
NB = int(os.environ.get("A32_NBOOT", "1000")); NSH = 200
F3S = ["lead", "active", "tail", "spw"]
FACT = {"F1": F1, "F2": F2, "F3": F3, "F3s": F3S, "F6": F6} | {f"one:{k}": [k] for k in ("lead", "active", "tail", "spw", "len_pw")}
ARMS = ["c4d", "v5d", "s8d", "s8dv", "s8de"]; XS = ["v5d", "s8d", "s8dv", "s8de"]; SEEDS = (1, 3, 5)
SEC = ["all", "iph_ho", "conv_ho", "home"]
RES = dict(settings=dict(thr=THR, ema_beta=BETA, nboot=NB, n_split_half=NSH, dry=DRY))
L = [f"# a32 phase D readout (PLAN 8.4){' - DRY RUN on conf40 C4 / V5 (code check only)' if DRY else ''}", ""]
_cache = {}


def feat(npz, words):
    if npz not in _cache:
        if not npz or not os.path.exists(npz): _cache[npz] = None
        else:
            try:
                with np.load(npz, allow_pickle=True) as z: d = C.features({k: z[k] for k in z.files}, words, THR, BETA)
            except Exception as e:
                print("unreadable npz", npz, e, flush=True); d = dict(bad="unreadable")
            _cache[npz] = None if "bad" in d else d
    return _cache[npz]


# ------------------------------------------------------------------ items, real takes, references
ITEMS = {r["sid"]: r for r in jl(GATE / "items.jsonl")}; WORDS = {s: r["words"] for s, r in ITEMS.items()}
G4R = jl(G4 / "items.jsonl"); DTXT = {C.N(r["text"]) for r in G4R}
assert len(ITEMS) == len(G4R) == (40 if DRY else 70), (len(ITEMS), len(G4R))
R0 = []
for r in G4R:
    d = feat(str(SV / f"t2m2/crops/npz/{r['real_id']}.npz"), WORDS[r["sid"]])
    if d: R0.append({**d, "sid": r["sid"], "seed": 0, "npz": str(SV / f"t2m2/crops/npz/{r['real_id']}.npz"), "words": WORDS[r["sid"]]})
T = collections.defaultdict(list)
for r in C.references():
    if r["norm"] in DTXT: continue  # T_mac' etc.: D70 texts out (B70 already out)
    d = feat(r["npz"], r["words"])
    if d: T[r["src"]].append({**r, **d}); T["all"].append({**r, **d})
for s in ("all", "iph", "conv"): T[f"{s}_ho"] = [c for c in T[s] if not c.get("lora")]
T = dict(T); WT = {t: [C.SHARE[c["src"]] / sum(1 for x in T[t] if x["src"] == c["src"]) for c in T[t]] for t in ("all", "all_ho")}
KEYS = sorted({k for v in FACT.values() for k in v})
TC = {(tn, k): (lambda t, w: (t, w, C.wsd(t, w) if len(t) > 1 else 0.0))(*C.col(T[tn], k, WT.get(tn))) for tn in T for k in KEYS}


def D(X, tn, fac):
    if not X: return np.nan
    v = []
    for k in FACT[fac]:
        x, _ = C.col(X, k); t, w, sd = TC[(tn, k)]
        if len(x) and len(t) and sd > 0: v.append(C.w1(x, t, None, w) / sd)
    return float(np.mean(v)) if v else np.nan


# ------------------------------------------------------------------ generated cells
def cells():
    if not DRY: return {a: [(GEN / f"{a}_s{s}", s, "dph", f"{a}_s{s}") for s in SEEDS] for a in ARMS}
    c4 = [(r["rundir"], r["seed"], "b70_c4", r["name"]) for r in C.b70_runs() if r["recipe"] == "c4" and "a24/conf/" in (r["rundir"] or "")]
    return {"c4d": c4, "v5d": [(A32 / f"gen/v5c_s{s}", s, "v5t", f"v5c_s{s}") for s in SEEDS]}


S = {}
for arm, cl in cells().items():
    orig, passed, n0 = [], [], 0
    for rundir, seed0, group, run in cl:
        by = {c["sid"]: bool(c["ok"]) for c in jl(f"{rundir}/check.jsonl") if int(c["seed"]) == seed0}
        for sid, ok in sorted(by.items()):
            if sid not in WORDS: continue
            n0 += 1
            npz = f"{rundir}/npz/{sid}.npz" if ok else str(RC / f"{group}__{run}__{sid}_s{seed0}.npz")
            d = feat(npz, WORDS[sid])
            if d: c = {**d, "sid": sid, "seed": seed0, "npz": npz, "words": WORDS[sid], "ok0": ok}; orig.append(c); passed += [c] if ok else []
    S[arm] = dict(orig=orig, passed=passed, attempts=n0)
ARMS = [a for a in ARMS if S.get(a, {}).get("orig")]; XS = [a for a in XS if a in ARMS]
RES["counts"] = {a: dict(attempts=S[a]["attempts"], orig_with_features=len(S[a]["orig"]), passed=len(S[a]["passed"]),
                         pass_rate=len(S[a]["passed"]) / max(S[a]["attempts"], 1)) for a in ARMS} | {"R0_D": len(R0), "T_mac'": len(T["mac"])}
L += ["## Counts", "", "| arm | original attempts | with features | passed | pass rate |", "|---|---|---|---|---|"]
L += [f"| {a} | {v['attempts']} | {v['orig_with_features']} | {v['passed']} | {v['pass_rate']:.2f} |" for a, v in RES["counts"].items() if isinstance(v, dict)]
L += ["", f"R0_D real takes with features: {len(R0)}; T_mac' clips: {len(T['mac'])}", ""]

# ------------------------------------------------------------------ split-half margins on T_mac' (8.1b.10, weaker margin: no second takes)
RNG = np.random.default_rng(20261214)


def margins(tn, n):
    pop = T[tn]; n = min(n, len(pop) // 3); out = collections.defaultdict(list)
    for _ in range(NSH):
        i = RNG.permutation(len(pop)); h1 = [pop[j] for j in i[:n]]; txt1 = {c["norm"] for c in h1}
        h2 = [c for c in (pop[j] for j in i[n:]) if c["norm"] not in txt1][:n]; txt = txt1 | {c["norm"] for c in h2}
        rest = [c for c in pop if c["norm"] not in txt]
        for f in ("F1", "F2"): out[f].append(abs(C.factor_dist(h1, rest, FACT[f])[0] - C.factor_dist(h2, rest, FACT[f])[0]))
    return {f: float(np.percentile(v, 95)) for f, v in out.items()}, n


M, n_m = margins("mac", len(G4R)); RES["margins"] = dict(**M, n=n_m)

# ------------------------------------------------------------------ conditional ES (8.1b.7) against the D70 real takes
allA = np.concatenate([C.series(dict(np.load(c["npz"], allow_pickle=True)))["a"] for c in T["all"][:400]])
MU, SDA = float(allA.mean()), float(allA.std())


def psi(c):
    with np.load(c["npz"], allow_pickle=True) as z: a = C.series({k: z[k] for k in z.files})["a"]
    x = a[c["start"]:c["end"] + 1]
    return (np.interp(np.linspace(0, len(x) - 1, 64), np.arange(len(x)), x) - MU) / SDA


real_psi = {c["sid"]: psi(c) for c in R0 if "start" in c}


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


def tost(X, Y, seed):
    ex, ey = es_by_sid(X), es_by_sid(Y); ss = sorted(set(ex) & set(ey)); rng = np.random.default_rng(seed)
    if len(ss) < 10: return dict(n=len(ss), x_noninferior=False)
    d = np.array([ex[s] - ey[s] for s in ss]); e = np.array([ey[s] for s in ss])
    halves = [abs(e[p[:len(p) // 2]].mean() - e[p[len(p) // 2:]].mean()) for p in (rng.permutation(len(ss)) for _ in range(200))]
    delta = float(np.percentile(halves, 95)); bs = d[rng.integers(0, len(d), (NB, len(d)))].mean(1)
    lo, up = float(np.percentile(bs, 5)), float(np.percentile(bs, 95)); mdm = 2.49 * d.std(ddof=1) / np.sqrt(len(d))
    return dict(n=len(ss), mean_diff=float(d.mean()), ci90=[lo, up], margin=delta, min_detectable=float(mdm),
                x_noninferior=bool(up < delta), resolved=bool(mdm <= delta))


def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for k, i in enumerate(o): run = max(run, min(1.0, (m - k) * ps[i])); adj[i] = run
    return adj


# ------------------------------------------------------------------ paired sentence bootstrap
def boot(X, Y, tn, facs, tag):
    """D per seed, averaged over seeds; X, Y and R0 resampled together by sentence. Returns point + draws per factor."""
    sids = sorted({c["sid"] for c in X} & {c["sid"] for c in Y} & {c["sid"] for c in R0})
    grp = lambda cl: {s: [c for c in cl if c["sid"] == s] for s in sids}
    gx, gy, gr = grp(X), grp(Y), grp(R0)

    def dset(G, dr, fac):
        cl = [c for s in dr for c in G.get(s, [])]; seeds = sorted({c["seed"] for c in cl})
        return float(np.mean([D([c for c in cl if c["seed"] == sd], tn, fac) for sd in seeds])) if cl else np.nan

    rng = np.random.default_rng(zlib.crc32(f"{tag}:{tn}".encode()))
    draws = [list(rng.choice(sids, size=len(sids), replace=True)) for _ in range(NB)]
    out = {}
    for f in facs:
        pt = (dset(gx, sids, f), dset(gy, sids, f), dset(gr, sids, f))
        bs = np.array([(dset(gx, dr, f), dset(gy, dr, f), dset(gr, dr, f)) for dr in draws])
        out[f] = dict(n=len(sids), x=pt[0], y=pt[1], d0=pt[2], bs=bs)
    return out


def summ(b):
    x, y, d0, bs = b["x"], b["y"], b["d0"], b["bs"]; dif = bs[:, 0] - bs[:, 1]; ok = np.isfinite(dif)
    return dict(n=b["n"], x=x, y=y, d0=d0, diff=x - y, ci95=[float(np.percentile(dif[ok], 2.5)), float(np.percentile(dif[ok], 97.5))],
                ci90=[float(np.percentile(dif[ok], 5)), float(np.percentile(dif[ok], 95))],
                p_one=float((np.sum(dif[ok] >= 0) + 1) / (ok.sum() + 1)), se=float(np.std(dif[ok])))


def ratio(b):
    x, y, d0, bs = b["x"], b["y"], b["d0"], b["bs"]; rb = (bs[:, 0] - bs[:, 2]) / (bs[:, 1] - bs[:, 2]); rb = rb[np.isfinite(rb)]
    return dict(r=float((x - d0) / (y - d0)) if y != d0 else np.nan, ci95=[float(np.percentile(rb, 2.5)), float(np.percentile(rb, 97.5))],
                c4_gap=float(y - d0))


def primary(variant):
    rows = {}
    for X in XS:
        b = boot(S[X][variant], S["c4d"][variant], "mac", ["F1", "F2", "F3", "F3s"], f"{variant}:{X}")
        rows[X] = dict(F3=summ(b["F3"]), F3_ratio=ratio(b["F3"]), F3s=summ(b["F3s"]), F3s_ratio=ratio(b["F3s"]),
                       F1=summ(b["F1"]), F2=summ(b["F2"]), es=tost(S[X][variant], S["c4d"][variant], zlib.crc32(X.encode())))
    ph = holm([rows[X]["F3"]["p_one"] for X in XS]); phs = holm([rows[X]["F3s"]["p_one"] for X in XS])
    for X, p, q in zip(XS, ph, phs):
        r = rows[X]; r["F3"]["p_holm"] = float(p); r["F3s"]["p_holm"] = float(q)
        r["timing_ok"] = bool(r["F3_ratio"]["r"] <= 0.5 and r["F3"]["diff"] < 0 and p < 0.05)
        r["timing_span_only_ok"] = bool(r["F3s_ratio"]["r"] <= 0.5 and r["F3s"]["diff"] < 0 and q < 0.05)
        for f in ("F1", "F2"):
            r[f]["margin"] = M[f]; r[f]["noninferior"] = bool(r[f]["ci90"][1] < M[f]); r[f]["resolved"] = bool(2.49 * r[f]["se"] <= M[f])
        r["pass"] = bool(r["timing_ok"] and r["F1"]["noninferior"] and r["F2"]["noninferior"] and r["es"].get("x_noninferior", False))
    return rows


RES["primary"] = {v: primary(v) for v in ("orig", "passed")}
P = RES["primary"]["orig"]; RES["phase_D_succeeds"] = any(P[X]["pass"] for X in XS)
L += ["## Primary rule 8.4.4 (T_mac', all original attempts)", "",
      f"Margins (95th pct of |D(H1) - D(H2)|, {NSH} sentence-disjoint real half pairs, n {n_m}): F1 {M['F1']:.3f}, F2 {M['F2']:.3f}.", "",
      "| arm | F3 D x / c4d / d0 | r [95% CI] | diff [95% CI], Holm p | F2 diff [90% CI] | F1 diff [90% CI] | ES diff [90% CI], margin | PASS |",
      "|---|---|---|---|---|---|---|---|"]
for X in XS:
    r = P[X]; f3, rt = r["F3"], r["F3_ratio"]; es = r["es"]
    esx = (f"{es['mean_diff']:+.3f} [{es['ci90'][0]:+.3f}, {es['ci90'][1]:+.3f}], {es['margin']:.3f}" if "mean_diff" in es else f"n {es['n']}")
    L.append(f"| {X} | {f3['x']:.3f} / {f3['y']:.3f} / {f3['d0']:.3f} | {rt['r']:.2f} [{rt['ci95'][0]:.2f}, {rt['ci95'][1]:.2f}] | "
             f"{f3['diff']:+.3f} [{f3['ci95'][0]:+.3f}, {f3['ci95'][1]:+.3f}], {f3['p_holm']:.3f} | "
             f"{r['F2']['diff']:+.3f} [{r['F2']['ci90'][0]:+.3f}, {r['F2']['ci90'][1]:+.3f}] | {r['F1']['diff']:+.3f} [{r['F1']['ci90'][0]:+.3f}, {r['F1']['ci90'][1]:+.3f}] | "
             f"{esx} | **{'yes' if r['pass'] else 'no'}** |")
L += ["", f"**Phase D {'succeeds' if RES['phase_D_succeeds'] else 'does not succeed'}** (an arm passes: timing r <= 0.5 and closer with "
      "Holm p < 0.05, F1 / F2 / ES non-inferior).", "",
      "Unresolved (min. detectable 2.49 SE > margin): " + (", ".join(f"{X} {f}" for X in XS for f in ("F1", "F2") if not P[X][f]["resolved"]) or "none"), "",
      "### Secondary: span-only timing F3s (lead / active / tail / spw; no clip length) and passed-only", "",
      "| arm | F3s r [95% CI] | F3s diff, Holm p | timing ok (span-only) | passed-only: F3 r, pass |", "|---|---|---|---|---|"]
PP = RES["primary"]["passed"]
for X in XS:
    r = P[X]
    L.append(f"| {X} | {r['F3s_ratio']['r']:.2f} [{r['F3s_ratio']['ci95'][0]:.2f}, {r['F3s_ratio']['ci95'][1]:.2f}] | {r['F3s']['diff']:+.3f}, "
             f"{r['F3s']['p_holm']:.3f} | {r['timing_span_only_ok']} | {PP[X]['F3_ratio']['r']:.2f}, {PP[X]['pass']} |")
L.append("")

# ------------------------------------------------------------------ attribution per timing feature
ATT = [(a, b) for a, b in (("s8d", "c4d"), ("s8dv", "v5d"), ("s8de", "s8d"), ("v5d", "c4d")) if a in ARMS and b in ARMS]
RES["attribution"] = {}
L += ["## Attribution (T_mac', single-feature D, X - Y [95% CI]; medians in s)", "",
      "| contrast | " + " | ".join(f"{k} D diff" for k in ("lead", "active", "tail", "spw", "len_pw")) + " | median lead / tail X vs Y |", "|---" * 7 + "|"]
for a, b in ATT:
    bb = boot(S[a]["orig"], S[b]["orig"], "mac", [f"one:{k}" for k in ("lead", "active", "tail", "spw", "len_pw")], f"att:{a}:{b}")
    sm = {k: summ(bb[f"one:{k}"]) for k in ("lead", "active", "tail", "spw", "len_pw")}
    med = lambda cl, k: float(np.median(C.col(cl, k)[0])) if len(C.col(cl, k)[0]) else np.nan
    RES["attribution"][f"{a}-{b}"] = {k: {kk: v[kk] for kk in ("diff", "ci95", "p_one")} for k, v in sm.items()}
    L.append(f"| {a} - {b} | " + " | ".join(f"{sm[k]['diff']:+.3f} [{sm[k]['ci95'][0]:+.3f}, {sm[k]['ci95'][1]:+.3f}]" for k in sm) +
             f" | {med(S[a]['orig'], 'lead'):.2f} / {med(S[a]['orig'], 'tail'):.2f} vs {med(S[b]['orig'], 'lead'):.2f} / {med(S[b]['orig'], 'tail'):.2f} |")
L.append("")

# ------------------------------------------------------------------ other targets: F1 + F2 direction rule (8.1b.5 on D), F3 descriptive
RES["secondary_targets"] = {}
L += ["## Other targets (F1 + F2 direction rule as 8.1b.5 on D differences, Holm over the arms per target x factor; F3 descriptive)", "",
      "| arm | " + " | ".join(SEC) + " |", "|---" * (len(SEC) + 1) + "|"]
sec = {X: {} for X in XS}
for tn in SEC:
    if tn not in T or len(T[tn]) < 20: continue
    bs = {X: boot(S[X]["orig"], S["c4d"]["orig"], tn, ["F1", "F2", "F3"], f"sec:{X}") for X in XS}
    for f in ("F1", "F2"):
        sm = {X: summ(bs[X][f]) for X in XS}
        p2 = holm([2 * min(sm[X]["p_one"], 1 - sm[X]["p_one"]) for X in XS])
        for X, p in zip(XS, p2): sec[X][f"{tn}:{f}"] = dict(diff=sm[X]["diff"], ci95=sm[X]["ci95"], p_holm=float(p))
    for X in XS: sec[X][f"{tn}:F3"] = dict(diff=summ(bs[X]["F3"])["diff"])
for X in XS:
    cells_ = []
    for tn in SEC:
        if f"{tn}:F1" not in sec[X]: cells_.append("n/a"); continue
        sg = {f: sec[X][f"{tn}:{f}"] for f in ("F1", "F2")}
        better = [f for f, v in sg.items() if v["diff"] < 0 and v["p_holm"] < 0.05]; worse = [f for f, v in sg.items() if v["diff"] > 0 and v["p_holm"] < 0.05]
        vd = "mixed" if better and worse else f"{X} closer" if better and all(v["diff"] <= 0 for v in sg.values()) else "c4d closer" if worse and all(v["diff"] >= 0 for v in sg.values()) else "none"
        cells_.append(f"{vd} (F1 {sg['F1']['diff']:+.2f}, F2 {sg['F2']['diff']:+.2f}, F3 {sec[X][f'{tn}:F3']['diff']:+.2f})")
    L.append(f"| {X} | " + " | ".join(cells_) + " |")
RES["secondary_targets"] = sec; L.append("")

# ------------------------------------------------------------------ mechanism medians
MK = ("frames", "lead", "tail", "active", "spw", "len_pw", "open_p95", "speed_act", "sharp", "mouth_px")
med = lambda cl, k: float(np.median(C.col(cl, k)[0])) if len(C.col(cl, k)[0]) else np.nan
mech = {"real D70" if not DRY else "real conf40": {k: med(R0, k) for k in MK}, "T_mac'": {k: med(T["mac"], k) for k in MK}}
mech.update({a: {k: med(S[a]["orig"], k) for k in MK} for a in ARMS}); RES["mechanism"] = mech
L += ["## Mechanism (medians, original attempts; s, frames at 25 fps)", "", "| set | " + " | ".join(MK) + " |", "|---" * (len(MK) + 1) + "|"]
L += [f"| {k} | " + " | ".join(f"{v[m]:.3g}" for m in MK) + " |" for k, v in mech.items()] + [""]

json.dump(RES, open(O / "d.json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))
(O / "summary.md").write_text("\n".join(L) + "\n"); print("\n".join(L))

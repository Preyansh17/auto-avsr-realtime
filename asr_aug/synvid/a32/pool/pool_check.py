"""PLAN 8.3.2 gate: full LV (V5-home) pool vs C2 on matched original attempts (fold, chunk, sid -> same sentence and first frame).
D difference vs T_home of the other day fold (primary) and T_all, F1 / F2 (F3 / F6 descriptive), template-cluster bootstrap 1,000.
Pass = F2 CI below 0 on T_home other fold AND F1 CI not above 0. usr2 env, CPU.
Inputs: a32/pool/x/gen_F<f>_c<k> (seed-1 originals; failed ones re-cropped as group v5p), a27/x/gen_F<f>_c<k> (C2; group C2).
Out: a32/pool/check.json (+ exit 4 on a gate fail, so the training relay stops)."""
import collections, json, os, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common as C  # noqa: E402
from common import SV, A32, jl, F1, F2, F3, F6  # noqa: E402

INS = json.load(open(A32 / "instr/instr.json")); THR = INS["thr"]; BETA = json.load(open(A32 / "s0/decisions.json"))["ema_beta"]
RC = A32 / "recrop/npz"; FACT = {"F1": F1, "F2": F2, "F3": F3, "F6": F6}; NB = int(os.environ.get("A32_NBOOT", "1000"))
NCH = int(os.environ.get("POOL_NCH", "12"))  # PLAN 8.3.9 LV-400: 4 (chunks c00-c03, matched C2 items)


def feat(npz, words):
    if not os.path.exists(npz): return None
    try:
        with np.load(npz, allow_pickle=True) as z: d = C.features({k: z[k] for k in z.files}, words, THR, BETA)
    except Exception as e:
        print("unreadable", npz, e); return None
    return None if "bad" in d else d


T = collections.defaultdict(list)
for r in C.references():
    d = feat(r["npz"], r["words"])
    if d: T[r["src"]].append({**r, **d}); T["all"].append({**r, **d})
T["home1"] = [c for c in T["home"] if c.get("fold") == 1]; T["home2"] = [c for c in T["home"] if c.get("fold") == 2]
WT = {"all": [C.SHARE[c["src"]] / sum(1 for x in T["all"] if x["src"] == c["src"]) for c in T["all"]]}
TC = {(tn, k): (lambda t, w: (t, w, C.wsd(t, w)))(*C.col(T[tn], k, WT.get(tn))) for tn in ("all", "home1", "home2") for k in F1 + F2 + F3 + F6}


def D(X, tn, fac):
    v = []
    for k in FACT[fac]:
        x, _ = C.col(X, k); t, w, sd = TC[(tn, k)]
        if len(x) and len(t) and sd > 0: v.append(C.w1(x, t, None, w) / sd)
    return float(np.mean(v)) if v else np.nan


def cell(gdir, items_dir, group):
    out, n0 = {}, 0
    for f in (1, 2):
        for k in range(NCH):
            c = f"c{k:02d}"; d = Path(gdir) / f"gen_F{f}_{c}"; it = {r["sid"]: r for r in jl(Path(items_dir) / f"items_F{f}_{c}/items.jsonl")}
            for ck in jl(d / "check.jsonl"):
                if int(ck["seed"]) != 1: continue
                n0 += 1; r = it[ck["sid"]]
                npz = str(d / f"npz/{ck['sid']}.npz") if ck["ok"] else str(RC / f"{group}__gen_F{f}_{c}__{ck['sid']}_s1.npz")
                x = feat(npz, r["words"])
                if x: out[(f, k, ck["sid"])] = {**x, "ok0": bool(ck["ok"]), "template": r["template"], "fold": f}
    return out, n0


V, nv = cell(A32 / "pool/x", A32 / "pool/x", "v5p"); B, nb = cell(SV / "a27/x", SV / "a27/x", "C2")


def other_fold(cl, fac):
    v = [D([c for c in cl if c["fold"] == f], "home2" if f == 1 else "home1", fac) for f in (1, 2) if any(c["fold"] == f for c in cl)]
    return float(np.mean(v))


def tboot(A, Bc, fn, seed):
    keys = sorted(set(A) & set(Bc)); tpl = collections.defaultdict(list)
    for k in keys: tpl[A[k]["template"]].append(k)
    tk = sorted(tpl); rng = np.random.default_rng(seed)
    draws = [[k for t in rng.choice(tk, size=len(tk), replace=True) for k in tpl[t]] for _ in range(NB)]; out = {}
    for fac in FACT:
        f = lambda ks: fn([A[k] for k in ks], fac) - fn([Bc[k] for k in ks], fac); bs = np.array([f(ks) for ks in draws])
        out[fac] = dict(n=len(keys), templates=len(tk), diff=f(keys), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
    return out


res = dict(counts=dict(v5h=dict(attempts=nv, with_features=len(V), pass_rate=float(np.mean([c["ok0"] for c in V.values()]))),
                       C2=dict(attempts=nb, with_features=len(B), pass_rate=float(np.mean([c["ok0"] for c in B.values()])))),
           home_other_fold=tboot(V, B, other_fold, 1), all=tboot(V, B, lambda cl, fac: D(cl, "all", fac), 2))
h = res["home_other_fold"]
res["gate_pass"] = bool(h["F2"]["ci"][1] < 0 and h["F1"]["ci"][0] <= 0)  # F2 closer; F1 CI not entirely above 0
res["n_chunks"] = NCH; json.dump(res, open(A32 / ("pool/check.json" if NCH == 12 else f"pool/check_n{NCH * 100}.json"), "w"), indent=1, default=float); print(json.dumps(res, indent=1, default=float))
sys.exit(0 if res["gate_pass"] else 4)

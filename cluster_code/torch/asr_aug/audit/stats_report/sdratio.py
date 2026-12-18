import json, os, collections
import numpy as np
from math import sqrt
OUT = os.path.dirname(os.path.abspath(__file__))
per = json.load(open(f"{OUT}/per_utt.json"))
D = collections.defaultdict(dict)
for k, v in per.items():
    model, arm, seed, split, b = k.split("|", 4)
    if split == "test":
        D[(model, arm)].setdefault(int(seed), {})[os.path.splitext(b)[0]] = v
utts = sorted(D[("whisper", "R")][1]); U = len(utts)
n = np.array([D[("whisper", "R")][1][u]["n"] for u in utts], float); N = n.sum()
mat = lambda m, a: np.array([[D[(m, a)][s][u]["err"] for u in utts] for s in sorted(D[(m, a)])], float)
rng = np.random.default_rng(3); B = 20000
def sb(X):
    J = len(X); g = X.mean(); rm = X.mean(1, keepdims=True); cm = X.mean(0, keepdims=True)
    ms = U * ((rm - g) ** 2).sum() / (J - 1); mr = ((X - rm - cm + g) ** 2).sum() / ((J - 1) * (U - 1))
    return max(0.0, (ms - mr) / U), mr, J
print("arm | boot2 SD | sentence-only SD | VC SE (sentence part + ANOVA seed part) | boot2/VC | residual share of VC var")
for m, a in [("whisper", x) for x in ["S", "M0.5", "M1", "M2", "M4", "A0.5", "B0.5", "D0.5"]] + [("nemotron", "S"), ("nemotron", "M0.5")]:
    E, E0 = mat(m, a), mat(m, "R")
    si = rng.integers(0, len(E), (B, len(E))); s0 = rng.integers(0, len(E0), (B, len(E0))); ui = rng.integers(0, U, (B, U))
    d2 = 100 * (np.take_along_axis(E[si].mean(1), ui, 1).sum(1) - np.take_along_axis(E0[s0].mean(1), ui, 1).sum(1)) / n[ui].sum(1)
    dd = E.mean(0) - E0.mean(0)
    ds = 100 * dd[ui].sum(1) / n[ui].sum(1)
    (b1, r1, J1), (b0, r0, J0) = sb(E), sb(E0)
    vc = 100 * sqrt(U * dd.var(ddof=1) + U ** 2 * (b1 / J1 + b0 / J0)) / N
    res = U * (r1 / J1 + r0 / J0) * 1e4 / N ** 2
    print(f"{m} {a} | {d2.std():.3f} | {ds.std():.3f} | {vc:.3f} | {d2.std()/vc:.2f} | {min(1, res/vc**2):.2f}")

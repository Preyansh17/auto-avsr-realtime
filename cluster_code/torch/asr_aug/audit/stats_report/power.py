"""Size/power of boot2 vs alternatives for the 7-seed confirmatory design, under a Poisson x lognormal-seed model fitted
to the 3-seed Whisper runs (sentence rates = pooled R/M0.5/M1/M2/M4 mean)."""
import json, os, collections, itertools
import numpy as np
from math import erf, sqrt
OUT = os.path.dirname(os.path.abspath(__file__))
per = json.load(open(f"{OUT}/per_utt.json"))
D = collections.defaultdict(dict)
for k, v in per.items():
    model, arm, seed, split, b = k.split("|", 4)
    if split == "test" and model == "whisper":
        D[arm].setdefault(int(seed), {})[b] = v
utts = sorted(D["R"][1]); U = len(utts)
n = np.array([D["R"][1][u]["n"] for u in utts], float); N = n.sum()
pool = np.vstack([np.array([[D[a][s][u]["err"] for u in utts] for s in sorted(D[a])], float) for a in ["R", "M0.5", "M1", "M2", "M4"]])
lam = pool.mean(0)
# pooled seed variance component over all 9 whisper arms (two-way ANOVA, no replication)
ms_s, ms_r = [], []
for a in D:
    X = np.array([[D[a][s][u]["err"] for u in utts] for s in sorted(D[a])], float)
    J = len(X); g = X.mean(); rm = X.mean(1, keepdims=True); cm = X.mean(0, keepdims=True)
    ms_s.append(U * ((rm - g) ** 2).sum() / (J - 1)); ms_r.append(((X - rm - cm + g) ** 2).sum() / ((J - 1) * (U - 1)))
sb2 = max(0, (np.mean(ms_s) - np.mean(ms_r)) / U)
tau_hat = sqrt(sb2) / lam.mean()
print(f"pooled MS_seed={np.mean(ms_s):.3f} MS_res={np.mean(ms_r):.3f} sigma2_seed={sb2:.4f} -> tau~{tau_hat:.2f} (relative seed sd)")

perms7 = None
def perm_p(E, E0):
    global perms7
    X = np.concatenate([E.sum(1), E0.sum(1)]); J = len(E)
    if perms7 is None or perms7.shape[1] != len(X):
        cs = list(itertools.combinations(range(len(X)), J)); perms7 = np.zeros((len(cs), len(X)), bool)
        for i, c in enumerate(cs): perms7[i, list(c)] = True
    st = (perms7 * X).sum(1) / J - (~perms7 * X).sum(1) / (len(X) - J)
    obs = X[:J].mean() - X[J:].mean()
    return (np.abs(st) >= abs(obs) - 1e-9).mean()

def boot2_p(E, E0, B, rng):
    J, J0 = len(E), len(E0)
    si = rng.integers(0, J, (B, J)); s0 = rng.integers(0, J0, (B, J0)); ui = rng.integers(0, U, (B, U))
    Em = E[si].mean(1); E0m = E0[s0].mean(1)
    d = (np.take_along_axis(Em, ui, 1).sum(1) - np.take_along_axis(E0m, ui, 1).sum(1)) / n[ui].sum(1)
    return min(1.0, 2 * min((d >= 0).mean(), (d <= 0).mean())), d

def vc_p(E, E0):  # variance-components z test: sentence part from paired seed-mean differences + ANOVA seed components
    d = E.mean(0) - E0.mean(0)
    def sb(X):
        J = len(X); g = X.mean(); rm = X.mean(1, keepdims=True); cm = X.mean(0, keepdims=True)
        ms = U * ((rm - g) ** 2).sum() / (J - 1); mr = ((X - rm - cm + g) ** 2).sum() / ((J - 1) * (U - 1))
        return max(0.0, (ms - mr) / U), J
    (b1, J1), (b0, J0) = sb(E), sb(E0)
    se = sqrt(U * d.var(ddof=1) + U ** 2 * (b1 / J1 + b0 / J0)) / N
    z = (d.sum() / N) / se if se > 0 else 0.0
    return 2 * (1 - 0.5 * (1 + erf(abs(z) / sqrt(2))))

rng = np.random.default_rng(11)
J = 7
for tau in (0.0, round(tau_hat, 2), 0.3):
    for delta_pp in (0.0, -1.0, -1.5, -2.0):
        f = 1 + (delta_pp / 100 * N) / lam.sum()      # multiplicative rate change giving delta_pp
        rej = collections.Counter(); covered = 0; sims = 300
        for t in range(sims):
            def draw(scale):
                b = rng.normal(0, tau, (J, 1))
                return rng.poisson(lam[None, :] * scale * np.exp(b - tau ** 2 / 2)).astype(float)
            E, E0 = draw(f), draw(1.0)
            p2, dist = boot2_p(E, E0, 2000, rng); pp = perm_p(E, E0); pv = vc_p(E, E0)
            lo, hi = np.percentile(100 * dist, [2.5, 97.5]); covered += lo <= delta_pp <= hi
            for name, p in (("boot2", p2), ("perm", pp), ("vc", pv)):
                rej[(name, 0.05)] += p < 0.05; rej[(name, 0.0167)] += p < 0.0167
        print(f"tau={tau:.2f} true delta={delta_pp:+.1f}pp: " + "  ".join(
            f"{nm}: {rej[(nm,0.05)]/sims:.2f}/{rej[(nm,0.0167)]/sims:.2f}" for nm in ("boot2", "perm", "vc"))
            + f"   boot2 95% interval coverage={covered/sims:.3f}   [reject rate @0.05/@0.0167]")

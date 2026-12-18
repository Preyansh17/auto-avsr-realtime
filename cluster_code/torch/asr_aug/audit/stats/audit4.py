"""Null-calibration simulation of the report.py inference procedures (both arms drawn from the same distribution).

Cell model: errors[s, j] ~ Poisson(mu_j * exp(b_s - sb^2/2)), b_s ~ N(0, sb^2) (run-level effect),
mu_j = mean errors of test sentence j over the 24 non-S 3-seed Whisper runs, n_j = words of sentence j.
Also an 'empirical' cell model: errors[s, j] drawn independently from sentence j's 24 observed values (no run effect).
Procedures (two-sided, null rejected when the interval excludes 0 / p < alpha):
  sent  : report.py main table - paired bootstrap over sentences of seed-averaged errors (95%)
  b2_95 : report.py --boot2 two-level bootstrap, 95%
  b2_H1 : two-level bootstrap at the first Holm level (alpha = 0.05/3)
  welch : Welch t on per-run corpus WER (95%)
  perm  : exact seed-label permutation of per-run corpus WER (n=7 only; 3432 splits)
"""
import itertools, pickle, sys, time
import numpy as np
from scipy import stats

BASE = "/scratch/pa2753/asr_aug"
D = pickle.load(open(f"{BASE}/audit/stats/test_rows.pkl", "rb"))
arms = ["R", "M0.5", "M1", "M2", "M4", "A0.5", "B0.5", "D0.5"]
utts = sorted(D[("whisper", "R", 1)])
nw = np.array([D[("whisper", "R", 1)][u]["n"] for u in utts], float)
OBS = np.array([[D[("whisper", a, s)][u]["err"] for u in utts] for a in arms for s in (1, 2, 3)], float)  # 24 x 40
mu = OBS.mean(0)
J = len(utts)
NSIM = int(sys.argv[1]) if len(sys.argv) > 1 else 600
BB = 2000
rng = np.random.default_rng(7)


def gen(n, sb, kind, r=1.0):
    if kind == "emp":
        X = OBS[rng.integers(0, len(OBS), (n, J)), np.arange(J)]
        return rng.binomial(X.astype(int), r).astype(float) if r < 1 else X
    b = rng.normal(0, sb, (n, 1))
    return rng.poisson(r * mu * np.exp(b - sb ** 2 / 2)).astype(float)


def boot2(E, E0):
    si = rng.integers(0, len(E), (BB, len(E))); s0 = rng.integers(0, len(E0), (BB, len(E0))); ui = rng.integers(0, J, (BB, J))
    Eb = np.take_along_axis(E[si].mean(1), ui, 1).sum(1); E0b = np.take_along_axis(E0[s0].mean(1), ui, 1).sum(1)
    return 100 * (Eb - E0b) / nw[ui].sum(1)


def sentboot(E, E0):
    e, e0 = E.mean(0), E0.mean(0)
    ui = rng.integers(0, J, (BB, J))
    return 100 * (e[ui].sum(1) - e0[ui].sum(1)) / nw[ui].sum(1)


def excl0(d, alpha):
    lo, hi = np.percentile(d, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return lo > 0 or hi < 0


combos7 = np.array([c for c in itertools.combinations(range(14), 7)])
mask7 = np.zeros((len(combos7), 14), bool)
mask7[np.arange(len(combos7))[:, None], combos7] = True

print(f"mu total errors {mu.sum():.1f} / {nw.sum():.0f} words; NSIM={NSIM}, B={BB}")
for kind, sb, dpp in [(k, s, d) for (k, s) in [("emp", 0.0), ("pois", 0.15)] for d in (1.0, 1.5, 2.0)]:
    r = 1 - dpp / (100 * mu.sum() / nw.sum())
    for n in (7, 10):
        t0 = time.time()
        rej = {k: 0 for k in ("sent", "b2_95", "b2_H1", "b2_H1_p", "welch", "welch_H1", "perm", "perm_H1")}
        ratio = []
        for _ in range(NSIM):
            E, E0 = gen(n, sb, kind, r), gen(n, sb, kind)
            ratio.append(E.sum(1).var(ddof=1) / max(E.var(0, ddof=1).sum(), 1e-9))
            rej["sent"] += excl0(sentboot(E, E0), 0.05)
            d = boot2(E, E0)
            rej["b2_95"] += excl0(d, 0.05)
            rej["b2_H1"] += excl0(d, 0.05 / 3)
            p = min(1.0, 2 * min((d >= 0).mean(), (d <= 0).mean()))
            rej["b2_H1_p"] += p < 0.05 / 3
            w, w0 = 100 * E.sum(1) / nw.sum(), 100 * E0.sum(1) / nw.sum()
            if w.std() + w0.std() > 0:
                pw = stats.ttest_ind(w, w0, equal_var=False).pvalue
                rej["welch"] += pw < 0.05; rej["welch_H1"] += pw < 0.05 / 3
            if n == 7:
                allv = np.concatenate([w, w0]); obs = abs(w.mean() - w0.mean())
                dif = np.abs((mask7 * allv).sum(1) / 7 - ((~mask7) * allv).sum(1) / 7)
                pp = (dif >= obs - 1e-9).mean()
                rej["perm"] += pp < 0.05; rej["perm_H1"] += pp < 0.05 / 3
        print(f"POWER delta=-{dpp:.1f}pp {kind:4s} sb={sb:.2f} n={n}: mean var-ratio={np.mean(ratio):.2f} | " +
              " ".join(f"{k}={v / NSIM:.3f}" for k, v in rej.items()) + f"  ({time.time() - t0:.0f}s)", flush=True)

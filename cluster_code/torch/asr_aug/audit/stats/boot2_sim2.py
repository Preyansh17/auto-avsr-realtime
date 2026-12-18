import json, collections, itertools, sys
import numpy as np
sys.path.insert(0, "/scratch/pa2753/asr_aug/audit/stats")
from recompute_lev import lev
try:
    from scipy import stats
except ImportError:
    stats = None

D = json.load(open("/scratch/pa2753/asr_aug/audit/stats/aligned.json"))
runs = collections.defaultdict(dict)
for k, v in D.items():
    m, a, s = k.split("|")
    runs[(m, a)][int(s)] = {b.rsplit(".", 1)[0]: (len(r), lev(r, h)) for b, (r, h) in v.items()}
U = sorted(runs[("whisper", "R")][1])
n = np.array([runs[("whisper", "R")][1][u][0] for u in U], float)
def M(model, arm):
    return np.array([[runs[(model, arm)][s][u][1] for u in U] for s in sorted(runs[(model, arm)])], float)

def boot2(E, E0, B, rng):
    si = rng.integers(0, len(E), (B, len(E))); s0 = rng.integers(0, len(E0), (B, len(E0)))
    ui = rng.integers(0, E.shape[1], (B, E.shape[1]))
    a = np.take_along_axis(E[si], ui[:, None, :], 2).mean(1).sum(1)
    b = np.take_along_axis(E0[s0], ui[:, None, :], 2).mean(1).sum(1)
    return 100 * (a - b) / n[ui].sum(1)

def pval(d):
    return min(1.0, 2 * min((d >= 0).mean(), (d <= 0).mean()))

def perm_seeds(E, E0):
    X = np.vstack([E, E0]); w = 100 * X.sum(1) / n.sum(); k = len(E)
    obs = w[:k].mean() - w[k:].mean()
    ds = [w[list(c)].mean() - w[[i for i in range(len(w)) if i not in c]].mean() for c in itertools.combinations(range(len(w)), k)]
    return obs, np.mean(np.abs(ds) >= abs(obs) - 1e-12), len(ds)

rng = np.random.default_rng(7)
pass  # print("== real data, seeds 1-3 ==")
for model, arms in (()) or (("whisper", ["M0.5", "A0.5", "D0.5", "S"]), ("nemotron", ["M0.5", "S"])):
    E0 = M(model, "R")
    for arm in arms:
        E = M(model, arm)
        d = boot2(E, E0, 20000, rng)
        w, w0 = 100 * E.sum(1) / n.sum(), 100 * E0.sum(1) / n.sum()
        welch = stats.ttest_ind(w, w0, equal_var=False) if stats else None
        obs, pp, nperm = perm_seeds(E, E0)
        print(f"{model} {arm}: point {obs:+.2f}; boot2 p={pval(d):.4f} 95% [{np.percentile(d,2.5):+.2f},{np.percentile(d,97.5):+.2f}] "
              f"98.33% [{np.percentile(d,100*0.0167/2):+.2f},{np.percentile(d,100*(1-0.0167/2)):+.2f}]; "
              f"welch t={welch.statistic:.2f} p={welch.pvalue:.3f}; seed-permutation p={pp:.3f} ({nperm} splits, min p {2/nperm:.3f})")

# variance decomposition (two-way ANOVA, seeds x sentences within arm), Whisper arms incl. R
print("\n== variance components (Whisper, per arm, error counts) ==")
for arm in []:
    E = M("whisper", arm); S_, K = E.shape
    r = E - E.mean(1, keepdims=True) - E.mean(0, keepdims=True) + E.mean()
    ms_seed = K * ((E.mean(1) - E.mean()) ** 2).sum() / (S_ - 1)
    ms_res = (r ** 2).sum() / ((S_ - 1) * (K - 1))
    print(f"{arm:5s} MS_seed={ms_seed:.3f} MS_resid={ms_res:.3f} sigma2_seed_shift={(ms_seed-ms_res)/K:+.4f} (per-sentence err units)")

# ---- null calibration simulation ----
# Null: both arms share sentence means mu_u; run = mu_u + b_s + eps_su, eps resampled from pooled Whisper residuals;
# then Poisson-ish integer noise is ignored (continuous). b_s sd chosen on a grid.
res = []
for arm in ["R", "M0.5", "A0.5", "D0.5", "M1", "M2", "M4", "B0.5"]:
    E = M("whisper", arm)
    res.append((E - E.mean(0, keepdims=True)) * np.sqrt(3 / 2))  # within-sentence deviation, df-corrected
res = np.concatenate([r.ravel() for r in res])
mu = np.vstack([M("whisper", a) for a in ["R", "M0.5", "A0.5", "D0.5", "M1", "M2", "M4", "B0.5"]]).mean(0)
simrng = np.random.default_rng(11)
NS, BB = 600, 1500
def sim(ns, sb, tau, shift):
    rej = collections.Counter()
    for _ in range(NS):
        delta = tau * simrng.standard_normal(len(mu))           # arm x sentence heterogeneity, population mean 0
        def gen(extra):
            return mu[None, :] + extra[None, :] + sb * simrng.standard_normal((ns, 1)) + simrng.choice(res, (ns, len(mu)))
        E, E0 = gen(delta + shift * mu), gen(np.zeros(len(mu)))
        d = boot2(E, E0, BB, simrng); p = pval(d)
        w, w0 = 100 * E.sum(1) / n.sum(), 100 * E0.sum(1) / n.sum()
        pw = stats.ttest_ind(w, w0, equal_var=False).pvalue
        ui = simrng.integers(0, len(mu), (BB, len(mu)))
        d1 = 100 * (E.mean(0)[ui].sum(1) - E0.mean(0)[ui].sum(1)) / n[ui].sum(1); p1 = pval(d1)
        # proposed: normal test, var = sentence-bootstrap var of seed-averaged diff + between-seed var of per-seed WER beyond what sentence noise implies is hard; use simple sum
        for name, pv in (("boot2", p), ("welch", pw), ("sent_only", p1)):
            rej[(name, 0.05)] += pv < 0.05; rej[(name, 0.0167)] += pv < 0.0167
    return " ".join(f"{nm}@{a}: {rej[(nm,a)]/NS:.3f}" for nm in ("boot2", "welch", "sent_only") for a in (0.05, 0.0167))
for ns in (3, 7):
    for sb, tau in ((0.13, 0.0), (0.18, 0.0), (0.0, 0.15), (0.03, 0.3)):
        print(f"NULL ns={ns} seed-shift sd={sb} arm-x-sentence sd={tau}: {sim(ns, sb, tau, 0.0)}", flush=True)
for ns in (7,):
    for shift in (-0.15, -0.25):  # relative WER change
        print(f"ALT ns={ns} rel change {shift} (~{shift*7.6:+.1f}pp) tau=0.15: {sim(ns, 0.03, 0.15, shift)}", flush=True)

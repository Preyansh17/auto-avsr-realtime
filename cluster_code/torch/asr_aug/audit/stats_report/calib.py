"""Calibration of report.py's two inference procedures (sentence-only paired bootstrap; two-level boot2) on Whisper data."""
import json, os, collections, itertools, sys
import numpy as np
OUT = os.path.dirname(os.path.abspath(__file__))
per = json.load(open(f"{OUT}/per_utt.json"))
D = collections.defaultdict(dict)
for k, v in per.items():
    model, arm, seed, split, b = k.split("|", 4)
    if split == "test":
        D[(model, arm)].setdefault(int(seed), {})[os.path.splitext(b)[0]] = v
utts = sorted(D[("whisper", "R")][1])
n = np.array([D[("whisper", "R")][1][u]["n"] for u in utts], float)
U = len(utts)
def mat(model, arm):
    return np.array([[D[(model, arm)][s][u]["err"] for u in utts] for s in sorted(D[(model, arm)])], float)

# ---------- variance components: two-way ANOVA seed x sentence (no replication) per arm
print("variance components (errors per sentence; 3 seeds x 40 sentences)")
comps = {}
for model, arms in (("whisper", ["R", "S", "M0.5", "M1", "M2", "M4", "A0.5", "B0.5", "D0.5"]), ("nemotron", ["R", "S", "M0.5"])):
    for arm in arms:
        X = mat(model, arm); J = X.shape[0]
        g = X.mean(); rm = X.mean(1, keepdims=True); cm = X.mean(0, keepdims=True)
        ms_seed = U * ((rm - g) ** 2).sum() / (J - 1)
        ms_res = ((X - rm - cm + g) ** 2).sum() / ((J - 1) * (U - 1))
        sb2 = max(0.0, (ms_seed - ms_res) / U)
        comps[(model, arm)] = (sb2, ms_res, X.mean(0))
        print(f"  {model:8s} {arm:5s} totals={X.sum(1).astype(int).tolist()} MS_seed={ms_seed:.3f} MS_res={ms_res:.3f} "
              f"sigma2_seed={sb2:.4f} sigma2_res={ms_res:.3f}  => U*s2_seed/s2_res={U*sb2/ms_res if ms_res else float('nan'):.2f} "
              f"(boot2 anticonservative in variance iff > J-1)")

def boot2_p(E, E0, B, rng):
    J, J0 = len(E), len(E0)
    si = rng.integers(0, J, (B, J)); s0 = rng.integers(0, J0, (B, J0)); ui = rng.integers(0, U, (B, U))
    Em = E[si].mean(1); E0m = E0[s0].mean(1)       # (B, U)
    d = (np.take_along_axis(Em, ui, 1).sum(1) - np.take_along_axis(E0m, ui, 1).sum(1)) / n[ui].sum(1)
    return min(1.0, 2 * min((d >= 0).mean(), (d <= 0).mean()))

def sent_p(E, E0, B, rng):
    dd = E.mean(0) - E0.mean(0)
    ui = rng.integers(0, U, (B, U))
    d = dd[ui].sum(1) / n[ui].sum(1)
    return min(1.0, 2 * min((d >= 0).mean(), (d <= 0).mean()))

def perm_p(E, E0):  # exact permutation over runs of the difference in mean total errors
    X = np.vstack([E, E0]).sum(1); J = len(E)
    obs = X[:J].mean() - X[J:].mean()
    st = []
    for c in itertools.combinations(range(len(X)), J):
        m = np.zeros(len(X), bool); m[list(c)] = True
        st.append(X[m].mean() - X[~m].mean())
    st = np.array(st)
    return (np.abs(st) >= abs(obs) - 1e-9).mean()

rng = np.random.default_rng(7)
# ---------- (1) empirical relabelling calibration over 15 'near-null' Whisper runs (R, M0.5, M1, M2, M4)
pool = np.vstack([mat("whisper", a) for a in ["R", "M0.5", "M1", "M2", "M4"]])
print("\nempirical relabelling over 15 near-null Whisper runs (R,M0.5,M1,M2,M4; per-run test WER %):",
      np.round(100 * pool.sum(1) / n.sum(), 2).tolist())
for J in (3, 7):
    ps2, pss = [], []
    for t in range(300):
        perm = rng.permutation(len(pool))
        E, E0 = pool[perm[:J]], pool[perm[J:2 * J]]
        ps2.append(boot2_p(E, E0, 2000, rng)); pss.append(sent_p(E, E0, 2000, rng))
    ps2, pss = np.array(ps2), np.array(pss)
    print(f"  J={J}: boot2 reject@0.05={np.mean(ps2 < 0.05):.3f} @0.0167={np.mean(ps2 < 0.0167):.3f} | "
          f"sentence-only bootstrap reject@0.05={np.mean(pss < 0.05):.3f} @0.0167={np.mean(pss < 0.0167):.3f}")

# ---------- (2) parametric null simulation: Poisson errors, sentence rates from pooled near-null runs, seed effect tau
lam = pool.mean(0)
sb2_R = comps[("whisper", "R")][0]
print(f"\nparametric null (Poisson x lognormal seed effect); sentence rates = pooled mean; mean total={lam.sum():.1f}")
for tau in (0.0, 0.1, 0.2, 0.3):
    for J in (3, 7):
        r2, rs, tot = [], [], []
        for t in range(400):
            def draw():
                b = rng.normal(0, tau, (J, 1))
                return rng.poisson(lam[None, :] * np.exp(b - tau ** 2 / 2)).astype(float)
            E, E0 = draw(), draw()
            r2.append(boot2_p(E, E0, 2000, rng)); rs.append(sent_p(E, E0, 2000, rng)); tot.append(E.sum(1).std(ddof=1))
        r2, rs = np.array(r2), np.array(rs)
        print(f"  tau={tau:.1f} J={J}: sd(run totals)~{np.mean(tot):.2f} | boot2 reject@0.05={np.mean(r2<0.05):.3f} "
              f"@0.0167={np.mean(r2<0.0167):.3f} | sentence-only reject@0.05={np.mean(rs<0.05):.3f} @0.0167={np.mean(rs<0.0167):.3f}")

# ---------- (3) alternatives on the actual 3-seed data
print("\nalternatives on seeds 1-3 (Whisper vs R): exact run-permutation p (C(6,3)=20 relabellings, min attainable p=0.1)")
for arm in ["S", "M0.5", "M1", "M2", "M4", "A0.5", "B0.5", "D0.5"]:
    E, E0 = mat("whisper", arm), mat("whisper", "R")
    print(f"  {arm}: perm p={perm_p(E, E0):.3f}  boot2 p={boot2_p(E, E0, 20000, rng):.4f}  sentence-only p={sent_p(E, E0, 20000, rng):.4f}")
for arm in ["S", "M0.5"]:
    E, E0 = mat("nemotron", arm), mat("nemotron", "R")
    print(f"  nemotron {arm}: perm p={perm_p(E, E0):.3f}  boot2 p={boot2_p(E, E0, 20000, rng):.4f}  sentence-only p={sent_p(E, E0, 20000, rng):.4f}")

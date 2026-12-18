"""Independent bootstrap / variance-component checks on the 3-seed runs."""
import itertools, json, pickle, statistics, sys
import numpy as np
from scipy import stats

BASE = "/scratch/pa2753/asr_aug"
D = pickle.load(open(f"{BASE}/audit/stats/test_rows.pkl", "rb"))
forb = set(json.load(open(f"{BASE}/data/audit.json"))["forbidden_words"])
ARMS = {"whisper": ["R", "S", "M0.5", "M1", "M2", "M4", "A0.5", "B0.5", "D0.5"], "nemotron": ["R", "S", "M0.5"]}
SEEDS = (1, 2, 3)


def mats(model):
    utts = sorted(D[(model, "R", 1)])
    nw = np.array([D[(model, "R", 1)][u]["n"] for u in utts], float)
    E = {a: np.array([[D[(model, a, s)][u]["err"] for u in utts] for s in SEEDS], float) for a in ARMS[model]}
    sdi = {a: np.array([[sum(D[(model, a, s)][u][k] for u in utts) for k in ("sub", "dele", "ins")] for s in SEEDS]).mean(0) for a in ARMS[model]}
    unseen = np.array([bool(forb & set(D[(model, "R", 1)][u]["ref"])) for u in utts])
    hits = {a: sum(any(w in D[(model, a, s)][u]["hyp"] for w in forb & set(D[(model, a, s)][u]["ref"])) for s in SEEDS for u, us in zip(utts, unseen) if us) for a in ARMS[model]}
    return utts, nw, E, sdi, unseen, hits


rng = np.random.default_rng(12345)
B = 100000
for model in ARMS:
    utts, nw, E, sdi, unseen, hits = mats(model)
    print(f"\n=== {model}: {len(utts)} utts, {nw.sum():.0f} words; unseen idx {np.where(unseen)[0].tolist()} words {nw[unseen].sum():.0f}")
    subsets = {"all": np.ones(len(utts), bool), "known": ~unseen, "unseen": unseen}
    for a in ARMS[model]:
        cells = []
        for k, m in subsets.items():
            w = 100 * E[a][:, m].sum(1) / nw[m].sum()
            cell = f"{k}: {w.mean():.2f}+-{w.std(ddof=1):.2f}"
            if a != "R":
                e, e0, n = E[a][:, m].mean(0), E["R"][:, m].mean(0), nw[m]
                idx = rng.integers(0, m.sum(), (B, m.sum()))
                dist = 100 * (e[idx].sum(1) - e0[idx].sum(1)) / n[idx].sum(1)
                cell += f" d={100*(e.sum()-e0.sum())/n.sum():+.2f} [{np.percentile(dist,2.5):+.2f},{np.percentile(dist,97.5):+.2f}]"
            cells.append(cell)
        print(f"{a:5s} | " + " | ".join(cells) + f" | hits {hits[a]}/12 | SDI {'/'.join(f'{x:.1f}' for x in sdi[a])}")

# ---- variance components: is there a run-level (seed) effect beyond per-cell noise? ----
print("\n=== run-level covariance check (per arm, 3 seeds): Var(total errors across seeds) vs sum_j Var_j(errors across seeds)")
for model in ARMS:
    utts, nw, E, *_ = mats(model)
    rat = []
    for a in ARMS[model]:
        vt = E[a].sum(1).var(ddof=1)
        vc = E[a].var(0, ddof=1).sum()
        rat.append((a, vt, vc))
        print(f"  {model:8s} {a:5s} var(total)={vt:6.2f}  sum var(cell)={vc:6.2f}  ratio={vt/max(vc,1e-9):.2f}  totals={E[a].sum(1).astype(int).tolist()}")
    a_ = [r for r in rat if r[0] != "S"]
    print(f"  {model} pooled (excl S): mean var(total)={np.mean([r[1] for r in a_]):.2f}  mean sum var(cell)={np.mean([r[2] for r in a_]):.2f}")

# ---- alternative seed-level tests vs R for the 3-seed whisper arms ----
print("\n=== seed-level tests (per-run corpus WER as the unit), whisper and nemotron, 3 v 3")
for model in ARMS:
    utts, nw, E, *_ = mats(model)
    w0 = 100 * E["R"].sum(1) / nw.sum()
    for a in ARMS[model][1:]:
        w = 100 * E[a].sum(1) / nw.sum()
        t = stats.ttest_ind(w, w0, equal_var=False)
        allv = np.concatenate([w, w0]); obs = w.mean() - w0.mean()
        perm = [allv[list(c)].mean() - allv[[i for i in range(6) if i not in c]].mean() for c in itertools.combinations(range(6), 3)]
        pp = np.mean(np.abs(perm) >= abs(obs) - 1e-12)
        print(f"  {model:8s} {a:5s} diff={obs:+.2f}  Welch t p={t.pvalue:.3f}  exact seed-permutation p={pp:.3f} (min possible {2/20:.2f})")

# ---- two-level bootstrap as in report.py on seeds 1-3 (own implementation, vectorised) ----
def boot2(E, E0, nw, B, rng):
    nS, nS0, J = len(E), len(E0), E.shape[1]
    si = rng.integers(0, nS, (B, nS)); s0 = rng.integers(0, nS0, (B, nS0)); ui = rng.integers(0, J, (B, J))
    Eb = E[si].mean(1)   # B x J (seed-averaged per sentence after seed resampling)
    E0b = E0[s0].mean(1)
    num = np.take_along_axis(Eb, ui, 1).sum(1) - np.take_along_axis(E0b, ui, 1).sum(1)
    return 100 * num / nw[ui].sum(1)

print("\n=== two-level bootstrap (own vectorised implementation), seeds 1-3")
for model in ARMS:
    utts, nw, E, *_ = mats(model)
    for a in ARMS[model][1:]:
        d = boot2(E[a], E["R"], nw, 100000, rng)
        p = min(1, 2 * min((d >= 0).mean(), (d <= 0).mean()))
        print(f"  {model:8s} {a:5s} point={100*(E[a].mean(0).sum()-E['R'].mean(0).sum())/nw.sum():+.2f} 95%=[{np.percentile(d,2.5):+.2f},{np.percentile(d,97.5):+.2f}] p={p:.4f}  SD_boot={d.std():.2f}")

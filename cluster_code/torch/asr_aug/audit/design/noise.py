import sys, glob, os, re, numpy as np, itertools
sys.path.insert(0, "/scratch/pa2753/asr_aug/code"); sys.path.insert(0, "/home/pa2753/auto-avsr-realtime")
from report import load
B = "/scratch/pa2753/asr_aug/runs"
arms = ["R", "M0.5", "M1", "M2", "M4", "A0.5", "B0.5", "D0.5"]
E = {}; utts = None
for a in arms:
    rows = []
    for d in sorted(glob.glob(f"{B}/whisper_{a}_seed[123]")):
        t = load(f"{d}/test_hyps.tsv")
        utts = utts or sorted(t); n = np.array([t[u]["n"] for u in utts], float)
        rows.append([t[u]["err"] for u in utts])
    E[a] = np.array(rows, float)
N = n.sum()
W = {a: 100 * E[a].sum(1) / N for a in arms}
for a in arms: print(a, np.round(W[a], 2), "mean %.2f sd %.2f" % (W[a].mean(), W[a].std(ddof=1)))
# one-way ANOVA across 8 arms on per-seed WER
allw = np.concatenate([W[a] for a in arms]); gm = allw.mean()
ssb = sum(3 * (W[a].mean() - gm) ** 2 for a in arms); ssw = sum(((W[a] - W[a].mean()) ** 2).sum() for a in arms)
dfb, dfw = len(arms) - 1, len(arms) * 2
F = (ssb / dfb) / (ssw / dfw)
pooled_sd = np.sqrt(ssw / dfw)
print(f"pooled within-arm seed sd = {pooled_sd:.2f} pp (df={dfw}); SE(3-seed mean)={pooled_sd/np.sqrt(3):.2f}; SE(diff of two 3-seed means)={pooled_sd*np.sqrt(2/3):.2f}")
# permutation test of F (shuffle the 24 runs across arms)
rng = np.random.default_rng(0); cnt = 0; P = 20000
lab = np.repeat(np.arange(8), 3)
for _ in range(P):
    p = rng.permutation(allw); ms = np.array([p[lab == k].mean() for k in range(8)])
    sb = 3 * ((ms - p.mean()) ** 2).sum(); sw = sum(((p[lab == k] - ms[k]) ** 2).sum() for k in range(8))
    cnt += (sb / dfb) / (sw / dfw) >= F
print(f"one-way F({dfb},{dfw}) = {F:.2f}, permutation p = {cnt/P:.3f}; observed range of arm means = {max(W[a].mean() for a in arms)-min(W[a].mean() for a in arms):.2f} pp")
# expected range of 8 means under the null (normal, sd = pooled/sqrt(3))
sim = rng.normal(0, pooled_sd / np.sqrt(3), size=(100000, 8)); r = sim.max(1) - sim.min(1)
print(f"null: expected range of 8 arm means {r.mean():.2f} pp (90% interval {np.percentile(r,5):.2f}-{np.percentile(r,95):.2f})")
# best-of-7 augmented arm vs R under the null: how often is min(aug) - R <= -1.94 ?
sim2 = rng.normal(0, pooled_sd / np.sqrt(3), size=(100000, 8)); d = sim2[:, 1:].min(1) - sim2[:, 0]
print(f"null: P(best of 7 augmented arms beats R by >= 1.94 pp) = {(d <= -1.94).mean():.3f}; by >= 1.79: {(d <= -1.79).mean():.3f}")
# sentence-level vs seed-level variance components for D0.5 vs R and A0.5 vs R
for a in ("D0.5", "A0.5", "M0.5"):
    dd = E[a].mean(0) - E["R"].mean(0); D = dd.sum() / N
    se_sent = np.sqrt(len(utts) * np.var(dd - D * n, ddof=1)) / N * 100
    se_seed = np.sqrt(W[a].var(ddof=1) / 3 + W["R"].var(ddof=1) / 3)
    print(f"{a} vs R: delta {100*D:+.2f}; SE sentence-only {se_sent:.2f}; SE seed-only {se_seed:.2f}; combined ~{np.hypot(se_sent, se_seed):.2f}")

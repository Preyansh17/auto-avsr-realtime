"""Is --boot2 (two-level bootstrap) conservative? Compare its SE with a variance-components SE that counts the
seed x sentence interaction once. Patient Whisper, seeds 4-10, arms vs R."""
import glob, os, re, sys
import numpy as np
from scipy import stats
sys.path.insert(0, "/scratch/pa2753/asr_aug/code")
from report import load
B = "/scratch/pa2753/asr_aug/runs"
for ck, sfx in (("best", ""), ("last", "_last")):
    runs = {}
    for d in sorted(glob.glob(f"{B}/whisper_*_seed*")):
        m = re.match(r"whisper_(.+)_seed(\d+)$", os.path.basename(d))
        if m and 4 <= int(m.group(2)) <= 10 and os.path.exists(f"{d}/test_hyps{sfx}.tsv"):
            runs.setdefault(m.group(1), {})[int(m.group(2))] = load(f"{d}/test_hyps{sfx}.tsv")
    utts = sorted(next(iter(runs["R"].values())))
    W = sum(next(iter(runs["R"].values()))[u]["n"] for u in utts)
    U = len(utts)
    M = lambda arm: np.array([[s[u]["err"] for u in utts] for s in runs[arm].values()], float)
    E0 = M("R")
    def comps(E):
        S = len(E)
        r = E - E.mean(1, keepdims=True) - E.mean(0, keepdims=True) + E.mean()
        sig_e = (r ** 2).sum() / ((S - 1) * (U - 1))
        return S, E.sum(1).var(ddof=1), sig_e
    rng = np.random.default_rng(1)
    print(f"\n== {ck} checkpoint, seeds 4-10, W={W} words, U={U} sentences")
    print("arm   delta  SE_boot2  SE_vc  ratio | p_boot2  p_vc(z)  p_vc(t, df=Welch)  | interaction share of boot var")
    for arm in ("M0.5", "A0.5", "D0.5"):
        E = M(arm)
        d = (E.mean(0) - E0.mean(0))
        point = 100 * d.sum() / W
        SA, vTA, eA = comps(E); SR, vTR, eR = comps(E0)
        seed_part = vTA / SA + vTR / SR
        inter = U * (eA / SA + eR / SR)
        sent_naive = U * d.var(ddof=1)
        v_vc = seed_part + max(0.0, sent_naive - inter)
        dist = np.empty(4000)
        for b in range(4000):
            si = rng.integers(0, SA, SA); s0 = rng.integers(0, SR, SR); ui = rng.integers(0, U, U)
            dist[b] = 100 * (E[si][:, ui].mean(0).sum() - E0[s0][:, ui].mean(0).sum()) / W
        p_b = min(1, 2 * min((dist >= 0).mean(), (dist <= 0).mean()))
        se_b, se_v = dist.std(), 100 * np.sqrt(v_vc) / W
        z = point / se_v
        # Welch-Satterthwaite df on seed part (dominant term)
        a_, b_ = vTA / SA, vTR / SR
        df = (a_ + b_) ** 2 / (a_ ** 2 / (SA - 1) + b_ ** 2 / (SR - 1))
        print(f"{arm:5s} {point:+6.2f}  {se_b:7.2f}  {se_v:5.2f}  {se_b/se_v:4.2f}  | {p_b:.3f}    {2*stats.norm.sf(abs(z)):.3f}    "
              f"{2*stats.t.sf(abs(z), df):.3f} (df {df:.1f})  | {100*inter/(seed_part+sent_naive):.0f}%")

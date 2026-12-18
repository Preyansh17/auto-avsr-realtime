import json, collections, statistics, sys
import numpy as np
sys.path.insert(0, "/scratch/pa2753/asr_aug/audit/stats")
from recompute_lev import lev

D = json.load(open("/scratch/pa2753/asr_aug/audit/stats/aligned.json"))
FORB = {"bad", "but", "hello", "music", "tired"}
runs = collections.defaultdict(dict)
for k, v in D.items():
    m, a, s = k.split("|")
    runs[(m, a)][int(s)] = {b: (r, h, lev(r, h)) for b, (r, h) in v.items()}

def sdi(r, h):
    # independent S/D/I backtrace preferring substitutions (jiwer-like)
    n, m = len(r), len(h)
    Dm = np.zeros((n + 1, m + 1), int); Dm[:, 0] = range(n + 1); Dm[0, :] = range(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            Dm[i, j] = min(Dm[i-1, j] + 1, Dm[i, j-1] + 1, Dm[i-1, j-1] + (r[i-1] != h[j-1]))
    return Dm[n, m]

rng = np.random.default_rng(12345)
for model, arms in (("whisper", ["R", "S", "A0.5", "B0.5", "D0.5", "M0.5", "M1", "M2", "M4"]), ("nemotron", ["R", "S", "M0.5"])):
    utts = sorted(runs[(model, "R")][1])
    ref = {u: runs[(model, "R")][1][u][0] for u in utts}
    unseen = [u for u in utts if FORB & set(ref[u])]
    subs = {"all": utts, "known": [u for u in utts if u not in unseen], "unseen": unseen}
    print(f"\n## {model}")
    def E(arm, us):
        return np.array([[runs[(model, arm)][s][u][2] for u in us] for s in sorted(runs[(model, arm)])], float)
    for arm in arms:
        cells = []
        for k, us in subs.items():
            n = np.array([len(ref[u]) for u in us], float)
            Ea = E(arm, us)
            w = 100 * Ea.sum(1) / n.sum()
            c = f"{w.mean():.2f} +- {w.std(ddof=1):.2f}"
            if arm != "R":
                e, e0 = Ea.mean(0), E("R", us).mean(0)
                idx = rng.integers(0, len(us), (20000, len(us)))
                dist = 100 * (e[idx].sum(1) - e0[idx].sum(1)) / n[idx].sum(1)
                pt = 100 * (e.sum() - e0.sum()) / n.sum()
                c += f" | {pt:+.2f} [{np.percentile(dist, 2.5):+.2f}, {np.percentile(dist, 97.5):+.2f}]"
            cells.append(c)
        hits = sum(any(w in runs[(model, arm)][s][u][1] for w in FORB & set(ref[u])) for s in runs[(model, arm)] for u in unseen)
        print(f"| {arm} | " + " | ".join(cells) + f" | {hits}/{3*len(unseen)}")
    if model == "nemotron":
        for arm in ("R", "S", "M0.5"):
            for s in (1, 2, 3):
                print(arm, s, [(" ".join(runs[(model, arm)][s][u][0]), " ".join(runs[(model, arm)][s][u][1])) for u in unseen])

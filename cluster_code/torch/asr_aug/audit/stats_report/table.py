import json, os, sys, re, statistics, collections
import numpy as np
OUT = os.path.dirname(os.path.abspath(__file__))
per = json.load(open(f"{OUT}/per_utt.json"))
# key: "model|arm|seed|split|basename"
D = collections.defaultdict(dict)
for k, v in per.items():
    model, arm, seed, split, b = k.split("|", 4)
    D[(model, arm, split)].setdefault(int(seed), {})[b] = v
forb = {"bad", "but", "hello", "music", "tired"}
rng = np.random.default_rng(12345)
B = 20000
for model in ("whisper", "nemotron"):
    arms = sorted({a for (m, a, s) in D if m == model}, key=lambda a: (a != "R", a != "S", a))
    R = D[(model, "R", "test")]
    utts = sorted(next(iter(R.values())))
    unseen = [u for u in utts if forb & set(R[1][u]["ref"])]
    subs = {"all": utts, "known": [u for u in utts if u not in unseen], "unseen": unseen}
    nw = {u: R[1][u]["n"] for u in utts}
    print(f"\n## {model}  utts={len(utts)} unseen={len(unseen)}")
    print("arm | per-seed test WER (all) | val | all | dAll [CI] | known | dKnown [CI] | unseen | dUnseen [CI] | hits | S/D/I")
    for arm in arms:
        T = D[(model, arm, "test")]
        V = D.get((model, arm, "val"))
        seeds = sorted(T)
        cells = []
        perseed = [100 * sum(T[s][u]["err"] for u in utts) / sum(nw[u] for u in utts) for s in seeds]
        cells.append(" ".join(f"{x:.2f}" for x in perseed))
        if V:
            vu = sorted(next(iter(V.values())))
            cells.append(f"{statistics.mean(100*sum(V[s][u]['err'] for u in vu)/sum(V[s][u]['n'] for u in vu) for s in sorted(V)):.2f}")
        else:
            cells.append("-")
        for name, us in subs.items():
            w = [100 * sum(T[s][u]["err"] for u in us) / sum(nw[u] for u in us) for s in seeds]
            cells.append(f"{np.mean(w):.2f} +- {np.std(w, ddof=1):.2f}")
            if arm == "R":
                cells.append("ref"); continue
            e = np.array([np.mean([T[s][u]["err"] for s in seeds]) for u in us])
            e0 = np.array([np.mean([R[s][u]["err"] for s in sorted(R)]) for u in us])
            n = np.array([nw[u] for u in us], float)
            pt = 100 * (e.sum() - e0.sum()) / n.sum()
            dist = []
            for _ in range(B // 1000):
                ix = rng.integers(0, len(us), (1000, len(us)))
                dist.append(100 * ((e - e0)[ix].sum(1)) / n[ix].sum(1))
            dist = np.concatenate(dist)
            cells.append(f"{pt:+.2f} [{np.percentile(dist,2.5):+.2f}, {np.percentile(dist,97.5):+.2f}]")
        hits = sum(any(w in T[s][u]["hyp"] for w in forb & set(R[1][u]["ref"])) for s in seeds for u in unseen)
        cells.append(f"{hits}/{len(seeds)*len(unseen)}")
        cells.append("/".join(f"{np.mean([sum(T[s][u][x] for u in utts) for s in seeds]):.1f}" for x in "SDI"))
        print(f"{arm} | " + " | ".join(cells))

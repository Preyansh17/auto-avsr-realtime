import json, os, collections
import numpy as np
OUT = os.path.dirname(os.path.abspath(__file__))
per = json.load(open(f"{OUT}/per_utt.json"))
D = collections.defaultdict(dict)
for k, v in per.items():
    model, arm, seed, split, b = k.split("|", 4)
    if split == "val":
        D[arm].setdefault(int(seed), {})[b] = v
utts = sorted(D["R"][1])
but = [u for u in utts if "but" in D["R"][1][u]["ref"]]
oth = [u for u in utts if u not in but]
print(f"val: {len(but)} 'but' sentences ({sum(D['R'][1][u]['n'] for u in but)} words), {len(oth)} others ({sum(D['R'][1][u]['n'] for u in oth)} words)")
print("arm | val WER all | val WER on 'but' sents | val WER others | 'but' recognised (of 45) | errors on 'but' sents per seed")
for arm in ["R", "S", "M0.5", "M1", "M2", "M4", "A0.5", "B0.5", "D0.5"]:
    S = D[arm]
    w = lambda us: np.mean([100 * sum(S[s][u]["err"] for u in us) / sum(S[s][u]["n"] for u in us) for s in S])
    hit = sum("but" in S[s][u]["hyp"] for s in S for u in but)
    print(f"{arm} | {w(utts):.2f} | {w(but):.2f} | {w(oth):.2f} | {hit} | {[sum(S[s][u]['err'] for u in but) for s in sorted(S)]}")

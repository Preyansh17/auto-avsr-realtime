import json, os, collections
import numpy as np
OUT = os.path.dirname(os.path.abspath(__file__))
per = json.load(open(f"{OUT}/per_utt.json"))
D = collections.defaultdict(dict)
for k, v in per.items():
    model, arm, seed, split, b = k.split("|", 4)
    if split == "test":
        D[(model, arm)].setdefault(int(seed), {})[os.path.splitext(b)[0]] = v
utts = sorted(D[("whisper", "R")][1])
for model, arm in (("nemotron", "S"), ("whisper", "D0.5"), ("whisper", "S")):
    d = []
    for u in utts:
        e = np.mean([D[(model, arm)][s][u]["err"] for s in (1, 2, 3)]); e0 = np.mean([D[(model, "R")][s][u]["err"] for s in (1, 2, 3)])
        d.append((e - e0, u))
    d.sort()
    tot = sum(x for x, _ in d)
    print(f"{model} {arm} vs R: total seed-mean error diff={tot:+.2f}; nonzero sentences={sum(1 for x,_ in d if abs(x)>1e-9)}; "
          f"largest +: {[ (round(x,2), D[(model,arm)][1][u]['ref'] and ' '.join(D[(model,arm)][1][u]['ref'])) for x,u in d[-3:]]}")
    print("   largest -:", [(round(x, 2), ' '.join(D[(model, arm)][1][u]['ref'])) for x, u in d[:3]])
    if model == "nemotron":
        for x, u in d[-3:]:
            print("     hyps:", [' '.join(D[(model, arm)][s][u]['hyp']) for s in (1, 2, 3)], "| R:", [' '.join(D[(model, 'R')][s][u]['hyp']) for s in (1, 2, 3)])

"""PLAN 7.31.7 D readout: per defect view, paired vs the clean (id) decode of the same soup on the 193 in-home clips. Plain-decode
edits per clip; 10k paired clip bootstrap (RandomState(0)), two-sided 95 % CI. Frozen reading: a defect MATTERS to the reader if the CI
lower bound of (view - id) errors is > 0; it HELPS if the CI upper is < 0; else "reader indifferent at n = 193". Also checks id against
the soup's stored a0.75 plain errors (rebuild sanity). Counts only. usage: d_read.py <run dir>"""
import json, sys
from pathlib import Path
import numpy as np
O = Path(sys.argv[1]); SV = Path("/scratch/pa2753/synvid")
P = lambda v: {x["rel_path"]: x for x in json.load(open(O / v / "evaluation/a20_home.predictions.json"))}
idp = P("id"); keys = sorted(idp); N = sum(idp[k]["reference_words"] for k in keys); IDX = np.random.RandomState(0).randint(0, len(keys), (10000, len(keys)))
e0 = np.array([idp[k]["edit_distance"] for k in keys], float)
stored = {x["rel_path"]: x["edit_distance"] for x in json.load(open(SV / "a25/runs/T0t/soup/a0.75/evaluation/a20_home.predictions.json"))}
rep = dict(clips=len(keys), words=N, id_errors=int(e0.sum()), stored_soup_errors=int(sum(stored[k] for k in keys)), views={})
for vd in sorted(p.name for p in O.iterdir() if (p / "evaluation/a20_home.predictions.json").exists()):
    if vd == "id": continue
    pv = P(vd); d = np.array([pv[k]["edit_distance"] for k in keys], float) - e0; s = d[IDX].sum(1); lo, hi = np.percentile(s, [2.5, 97.5])
    rep["views"][vd] = dict(errors=int(e0.sum() + d.sum()), diff=int(d.sum()), wer_pp=round(100 * d.sum() / N, 2), ci=[float(lo), float(hi)],
                            clips_worse=int((d > 0).sum()), clips_better=int((d < 0).sum()),
                            reading="matters" if lo > 0 else "helps" if hi < 0 else "reader indifferent at n = 193")
(O / "d_read.json").write_text(json.dumps(rep, indent=1) + "\n"); print(json.dumps(rep, indent=1))

"""A21 step 5, descriptive: arm - R in-home word errors inside each tercile of a step-0 covariate (default centre_off).
usage: a21_cov_arm.py ARM [covariate]   (seeds 1-5, WiSE 0.75; terciles as in a21_cov.py)"""
import json, sys
from pathlib import Path
import numpy as np
SV = Path("/scratch/pa2753/synvid"); ARM = sys.argv[1]; K = sys.argv[2] if len(sys.argv) > 2 else "centre_off"
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
home = jl(SV / "a20/split/roles/a20_home.jsonl"); clips = {r["id"]: r for r in jl(SV / "a21/cov/clips.jsonl")}


def errs(root):
    e = {}
    for s in range(1, 6):
        for r in json.loads((root / f"seed{s}/a0.75/evaluation/a20_home.predictions.json").read_text()):
            e[r["rel_path"]] = e.get(r["rel_path"], 0) + r["edit_distance"]
    return e


R, A = errs(SV / "a20/runs/R"), errs(SV / f"a21/runs/{ARM}")
v = np.array([clips[x["take_id"]][K] for x in home]); N = len(v); order = np.argsort(v, kind="stable")
W = np.array([clips[x["take_id"]]["words"] for x in home]); r = np.array([R[x["rel_path"]] for x in home]); a = np.array([A[x["rel_path"]] for x in home])
out = {}
for name, idx in (("low", order[: N // 3]), ("mid", order[N // 3: N - N // 3]), ("high", order[-(N // 3):])):
    out[name] = dict(clips=int(len(idx)), words=int(W[idx].sum()), R=int(r[idx].sum()), arm=int(a[idx].sum()), diff=int(a[idx].sum() - r[idx].sum()))
out = dict(arm=ARM, covariate=K, total=dict(R=int(r.sum()), arm=int(a.sum())), terciles=out)
(SV / f"a21/cov/arm_{ARM}_{K}.json").write_text(json.dumps(out, indent=1) + "\n"); print(json.dumps(out, indent=1))

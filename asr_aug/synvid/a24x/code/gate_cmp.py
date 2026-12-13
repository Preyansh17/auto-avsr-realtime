"""PLAN 7.24a gate: compare two smoke runs (unpatched source trainer vs a24x copy, new flags off). Equal = every trace line
(step, sample indices, k, hash of all RNG states incl. aug_rng) identical, and the first 20 logged records identical in
train_loss, train_loss_mean, val_loss, val_wer (and syn_seen when present). Prints a json verdict; exit 1 on mismatch.
usage: python gate_cmp.py <run_ref> <run_new> [<run_ref_repeat>]
The optional repeat of the reference gives the GPU noise floor if the losses are not bit-equal.
"""
import json
import sys
from pathlib import Path


def load(d):
    d = Path(d)
    tr = [json.loads(l) for l in (d / "trace.jsonl").read_text().splitlines() if l.strip()]
    lg = [json.loads(l) for l in (d / "train_log.jsonl").read_text().splitlines() if l.strip()]
    return tr, [r for r in lg if "step" in r][:20]


KEYS = ("train_loss", "train_loss_mean", "val_loss", "val_wer", "syn_seen")


def cmp(a, b):
    ta, la = a; tb, lb = b
    trace_eq = len(ta) == len(tb) and all(x == y for x, y in zip(ta, tb))
    n = min(len(la), len(lb))
    dmax = 0.0; exact = len(la) == len(lb) and len(la) >= 20
    for x, y in zip(la, lb):
        for k in KEYS:
            if k in x or k in y:
                if x.get(k) != y.get(k):
                    exact = False
                    if isinstance(x.get(k), (int, float)) and isinstance(y.get(k), (int, float)):
                        dmax = max(dmax, abs(x[k] - y[k]))
                    else:
                        dmax = float("inf")
    return {"trace_lines": [len(ta), len(tb)], "trace_equal": trace_eq, "records": n, "losses_exact": exact, "max_abs_diff": dmax}


ref, new = load(sys.argv[1]), load(sys.argv[2])
out = {"ref_vs_new": cmp(ref, new)}
if len(sys.argv) > 3:
    out["ref_vs_repeat"] = cmp(ref, load(sys.argv[3]))
r = out["ref_vs_new"]
ok = r["trace_equal"] and r["records"] >= 20 and (r["losses_exact"] or (
    "ref_vs_repeat" in out and out["ref_vs_repeat"]["trace_equal"] and r["max_abs_diff"] <= out["ref_vs_repeat"]["max_abs_diff"]))
out["pass"] = bool(ok)
print(json.dumps(out))
sys.exit(0 if ok else 1)

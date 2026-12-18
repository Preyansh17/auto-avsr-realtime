import sys; sys.path.insert(0, "/scratch/pa2753/f1/work/lb_attr/stress")
"""usage: eval_all.py <scenario>=<npz>|<pa0 rows>|<pa1 rows>|<stack_h csv>|<stack_l csv> ...   ('-' for missing)
Per scenario: A1 holdout seen score, v4b blend (from that scenario's audio), path_audio RATE0/RATE1, stackers; delta vs A1 and incremental deltas, lap-bootstrap 95% CI."""
import json
from common import *

tr, fo, h, L, tp, vm = setup()
ids = list(h.index)
hh = h.loc[ids]; truth = tr.loc[ids]; tps = {c: tp[c] for c in ids}
lap = lap_key(fo, ids)
sA, oA = score(hh[BASE], truth, L, tps)
print(f"A1 holdout seen (track-weighted) {sA:.4f}  clips {len(ids)}", flush=True)
Lv = hh.track.map(L).to_numpy(); fs = hh.fraction_start.to_numpy(); fe = hh.fraction_end.to_numpy()
span_a1 = ((fe - fs) % 1) * Lv
out = {}

def stat(new_o, ref_o):
    d = new_o.score.to_numpy() - ref_o.score.to_numpy()
    return boot_delta(d, ref_o.track.to_numpy(), lap)

def rows_o(p):
    r = pd.read_csv(p).set_index("clip_id").loc[ids]
    s, o = score(r[BASE], truth, L, tps)
    return s, o

for spec in sys.argv[1:]:
    name, rest = spec.split("=")
    npz, pa0, pa1, sth, stl = rest.split("|")
    R_ = {"scenario": name}
    Z = load_npz(npz); sp = clip_speeds(Z, 0)
    D = np.array([sp[c].sum() * 0.02 for c in ids])
    R_["audio_over_A1span_q25_50_75"] = [round(float(x), 4) for x in np.percentile(0.995 * D / span_a1, [25, 50, 75])]
    new = hh[BASE].copy(); new["fraction_end"] = (fs + (0.6 * span_a1 + 0.4 * 0.995 * D) / Lv) % 1
    sB, oB = score(new, truth, L, tps)
    R_["v4b"] = (sB, *stat(oB, oA))
    objs = {"A1": (sA, oA)}
    for k, p in (("pa0", pa0), ("pa1", pa1), ("stack_h", sth), ("stack_l", stl)):
        if p != "-":
            objs[k] = rows_o(p)
            R_[k] = (objs[k][0], *stat(objs[k][1], oA))
    inc = {}
    for a, b in (("pa0", "A1"), ("stack_h", "pa0"), ("pa1", "pa0"), ("stack_l", "pa1"), ("stack_l", "stack_h")):
        if a in objs and b in objs:
            inc[f"{a}-{b}"] = stat(objs[a][1], objs[b][1])
    R_["incremental"] = inc
    out[name] = R_
    print(f"== {name}  audio*0.995/A1span q25/50/75 {R_['audio_over_A1span_q25_50_75']}", flush=True)
    for k in ("v4b", "pa0", "pa1", "stack_h", "stack_l"):
        if k in R_:
            s, d, lo, hi = R_[k]
            print(f"   {k:8s} seen {s:.4f}  delta vs A1 {d:+.4f} [{lo:+.4f},{hi:+.4f}]  est-LB x20/23 {d * 20 / 23:+.4f}", flush=True)
    for k, (d, lo, hi) in inc.items():
        print(f"   inc {k:18s} {d:+.4f} [{lo:+.4f},{hi:+.4f}]", flush=True)
json.dump(out, open(WORK / "eval_all.json", "w"), indent=1, default=float)

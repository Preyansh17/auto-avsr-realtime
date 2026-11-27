"""A24 7.15 arm c4rt: retime generated training clips after generation (no new generation). CPU, usr2 env.
Per clip of a21/man/<SRC>.jsonl (devcrop npz), from the ApNet mouth-opening series (g4.py, same smoothing and activity
threshold thr_speed as pace13.py):
  a0, a1          first / last frame whose opening velocity > thr (active span)
  f               clip(REAL / speed_act, 1.0, 1.4), REAL = median real speed_act over heldout30 + conf40 (pace13.json)
  new clip        LEAD frames before a0 (0.12 s; real median lead 0.08-0.12 s), the active span resampled to
                  round(len / f) frames by nearest-frame index (no blending), TAIL frames after a1 (0.32 s), padded by
                  repeating the last frame when the clip ends sooner
Every per-frame array in the npz (gray96, missing, matrix, center, points, aperture, pts) is indexed the same way;
scalars are copied. Clips with no active frame are kept unchanged (counted). Speed is re-measured on the new clip.
Writes a24/s100/<DST>/npz/<id>.npz, a21/man/<DST>.jsonl (rows as SRC, video_path and domain replaced),
a24/s100/<DST>/retime.json (per clip) and retime_summary.json.
usage: retime.py SRC DST"""
import json, os, sys
import importlib.util
from statistics import median
import numpy as np, torch
os.environ.setdefault("T2M2_G4", "/scratch/pa2753/synvid/a21/ltx/g5")

SV = "/scratch/pa2753/synvid"; SRC, DST = sys.argv[1], sys.argv[2]
O = f"{SV}/a24/s100/{DST}"; os.makedirs(f"{O}/npz", exist_ok=True)
assert not os.path.exists(f"{SV}/a21/man/{DST}.jsonl"), f"manifest {DST} exists"
sp_ = importlib.util.spec_from_file_location("g4mod", f"{SV}/t2m2/code/g4.py"); g4 = importlib.util.module_from_spec(sp_); sp_.loader.exec_module(g4)
st = torch.load(f"{SV}/t2m2/g4/apnet.pth", map_location="cpu"); M = g4.ApNet(); M.load_state_dict(st["m"]); M.eval()
MU, SD = st["mu"], st["sd"]; THR = json.load(open(f"{SV}/a21/ltx/g5/g4_report.json"))["thr_speed"]
P13 = json.load(open(f"{SV}/a24/pace13/pace13.json"))
REAL = median([x["speed_act"] for S in P13.values() for x in S["real"].values() if x.get("speed_act") is not None])
LEAD, TAIL, FMAX = 3, 8, 1.4


def series(fr):
    ap = g4.aperture_series(M, MU, SD, fr, "cpu"); ap = np.convolve(ap, np.ones(3) / 3, mode="same")
    return np.abs(np.diff(ap)) * 25


def span(v):
    act = np.nonzero(v > THR)[0]
    return (int(act[0]), int(act[-1])) if len(act) else None


rows, per, unchanged = [], [], 0
for r in (json.loads(l) for l in open(f"{SV}/a21/man/{SRC}.jsonl") if l.strip()):
    z = dict(np.load(r["video_path"], allow_pickle=True)); n = len(z["gray96"])
    fr = np.clip(np.rint(z["gray96"].astype(np.float32)), 0, 255).astype(np.uint8); v = series(fr); sp = span(v)
    if sp is None:
        idx = np.arange(n); unchanged += 1; d = dict(id=r["id"], f=1.0, n0=n, n1=n, unchanged=True)
    else:
        a0, a1 = sp; s0 = float(np.percentile(v[a0:a1 + 1], 95)); f = float(np.clip(REAL / max(s0, 1e-6), 1.0, FMAX))
        m = max(2, int(round((a1 - a0 + 1) / f)))
        idx = np.concatenate([np.arange(max(0, a0 - LEAD), a0), np.rint(np.linspace(a0, a1, m)).astype(int),
                              np.minimum(np.arange(a1 + 1, a1 + 1 + TAIL), n - 1)])
        d = dict(id=r["id"], f=round(f, 3), n0=n, n1=len(idx), lead0=a0 / 25, active0=(a1 - a0 + 1) / 25, tail0=(n - 1 - a1) / 25,
                 speed_act0=round(s0, 3))
    out = {k: (a[idx] if isinstance(a, np.ndarray) and a.ndim >= 1 and len(a) == n else a) for k, a in z.items()}
    p = f"{O}/npz/{r['id']}.npz"; np.savez(p, **out)
    v1 = series(np.clip(np.rint(out["gray96"].astype(np.float32)), 0, 255).astype(np.uint8)); s1 = span(v1)
    if s1:
        d.update(lead1=s1[0] / 25, active1=(s1[1] - s1[0] + 1) / 25, tail1=(len(idx) - 1 - s1[1]) / 25,
                 speed_act1=round(float(np.percentile(v1[s1[0]:s1[1] + 1], 95)), 3), spw1=(s1[1] - s1[0] + 1) / 25 / max(len(r["transcript"].split()), 1))
    per.append(d); rows.append({**r, "video_path": p, "domain": DST})
open(f"{SV}/a21/man/{DST}.jsonl", "w").write("".join(json.dumps(x) + "\n" for x in rows))
json.dump(per, open(f"{O}/retime.json", "w"), indent=1)
md = lambda k: round(median([x[k] for x in per if x.get(k) is not None]), 3) if any(x.get(k) is not None for x in per) else None
summ = dict(src=SRC, dst=DST, clips=len(rows), unchanged=unchanged, real_speed_act=round(REAL, 3), thr=THR, lead_frames=LEAD, tail_frames=TAIL,
            f_cap=FMAX, capped=sum(x["f"] >= FMAX for x in per), **{f"median_{k}": md(k) for k in
            ("f", "n0", "n1", "lead0", "lead1", "active0", "active1", "tail0", "tail1", "speed_act0", "speed_act1", "spw1")})
json.dump(summ, open(f"{O}/retime_summary.json", "w"), indent=1); print(json.dumps(summ, indent=1))

import sys; sys.path.insert(0, "/scratch/pa2753/f1/work/lb_attr/stress")
"""Step 1: calibrate the per-lap test-like audio perturbation of the holdout speeds on v4b and on the test-only-lap audio/span statistics."""
import sys, json
import numpy as np, pandas as pd
from common import *

tr, fo, h, L, tp, vm = setup()
Z = load_npz(SPEED_TEST)
spd0 = clip_speeds(Z, 0)
spd1 = clip_speeds(Z, 1)
ids = [c for c in h.index if c in spd0 and h.at[c, "track"] not in UNSEEN]
print("holdout clips", len(h), "with audio, seen", len(ids), flush=True)
hh = h.loc[ids]
truth = tr.loc[ids]
Lv = hh.track.map(L).to_numpy()
fs, fe = hh.fraction_start.to_numpy(), hh.fraction_end.to_numpy()
span_a1 = ((fe - fs) % 1) * Lv
span_true = ((truth.fraction_end - truth.fraction_start) % 1).to_numpy() * Lv
D = np.array([spd0[c].sum() * 0.02 for c in ids])
lapk = lap_key(fo, ids)
# lap true mean speed m (telemetry speed_mps, all holdout clips of the lap pooled) and the clip's own mean
vs = pd.Series({c: vm[c][0] for c in ids}); vn = pd.Series({c: vm[c][1] for c in ids})
lap_m = (vs.groupby(lapk).sum() / vn.groupby(lapk).sum())
m_lap = lap_m.reindex(lapk).to_numpy()
m_clip = (vs / vn).to_numpy()
print("lap m: n laps", len(lap_m), "range", lap_m.min().round(1), lap_m.max().round(1), "| clip-mean vs lap-mean corr", np.corrcoef(m_lap, m_clip)[0, 1].round(3))

def b_of(m):
    return (0.934 * m + 4.41) / (0.985 * m + 0.57)

# clean baseline score components
s0, o0 = score(hh[BASE], truth, L, {c: tp[c] for c in ids})
print(f"A1 holdout seen: {s0:.4f}", flush=True)
fe_t = truth.fraction_end.to_numpy(); fs_t = truth.fraction_start.to_numpy()

def v4b_delta(Dp, w=0.6, base_span=span_a1, fs_=fs, fe_base=None, o=o0, ret_clip=False):
    new = w * base_span + (1 - w) * 0.995 * Dp
    fe_new = (fs_ + new / Lv) % 1
    e_span = Lv * np.abs((fe_new - fs_) - (fe_t - fs_t))
    s_span = np.clip(1 - e_span / 60, 0, 1)
    d = 0.15 * (s_span - o["s_span"].to_numpy()) * o["ok"].to_numpy()
    if ret_clip:
        return d
    return pd.Series(d).groupby(o.track.to_numpy()).mean().mean()

# check the analytical v4b delta against the full scorer once
new = hh[BASE].copy(); new["fraction_end"] = ((fs + (0.6 * span_a1 + 0.4 * 0.995 * D) / Lv) % 1)
s1, o1 = score(new, truth, L, {c: tp[c] for c in ids})
print(f"v4b clean (full scorer): {s0:.4f} -> {s1:.4f} ({s1 - s0:+.4f}); analytic {v4b_delta(D):+.4f}", flush=True)


# exact-footage-like rows: base span = truth (s_span 1), clean audio, blend 0.6/0.4
o_ex = o0.copy(); o_ex["s_span"] = 1.0
d_ex = v4b_delta(D, base_span=span_true, o=o_ex, ret_clip=True)
ex_tw = pd.Series(d_ex).groupby(o0.track.to_numpy()).mean().mean()
print(f"v4b on exact-footage-like rows (base span = truth, clean audio): track-weighted delta {ex_tw:+.4f} per clip; x 638/7108 = {ex_tw * 638 / 7108:+.5f} seen-level", flush=True)
uniq = np.unique(lapk)
rows = []
for g in (1.0, 0.9953):
    for sd in (0.0, 0.02, 0.025, 0.03, 0.035, 0.04, 0.045, 0.06):
        for rep in range(40):
            rng = np.random.default_rng(1000 + rep)
            e = pd.Series(rng.normal(0, sd, len(uniq)), index=uniq)
            f = g * b_of(m_lap) * np.exp(e.reindex(lapk).to_numpy())
            Dp = f * D
            r = 0.995 * Dp / span_a1
            rows.append(dict(g=g, sd=sd, rep=rep, med=np.median(r), q25=np.percentile(r, 25), q75=np.percentile(r, 75), dv4b=v4b_delta(Dp)))
G = pd.DataFrame(rows)
S = G.groupby(["g", "sd"]).mean().drop(columns="rep"); S["dv4b_sd"] = G.groupby(["g", "sd"]).dv4b.std()
print(S.round(4).to_string())
S.to_csv(WORK / "calib_grid2.csv")
# per-draw v4b delta with the exact rows mixed in (seen-level LB-equivalent): 0.9102*d_nonexact + 0.0898*ex
G["dv4b_all"] = 0.9102 * G.dv4b + 638 / 7108 * ex_tw
print(G.groupby(["g", "sd"]).dv4b_all.mean().round(4).unstack(0).to_string())

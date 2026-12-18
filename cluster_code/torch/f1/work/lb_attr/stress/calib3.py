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


from submission import track_csv
def mp(t):
    if t not in MAPS:
        m = pd.read_csv(track_csv(DATA, t))
        f, xy = m.fraction.to_numpy(), m[["x_m", "y_m"]].to_numpy()
        fd = np.linspace(0, 1, 20001)
        MAPS[t] = (fd, np.c_[np.interp(fd, f, xy[:, 0], period=1), np.interp(fd, f, xy[:, 1], period=1)])
    return MAPS[t]
def proj(t, p, fs, fe):
    fd, xyd = mp(t)
    w = fe - fs
    base = np.linspace(fs - 0.3 * w - 0.002, fe + 0.3 * w + 0.002, 3000)
    c = np.mod(base, 1)
    cx = np.c_[np.interp(c, fd, xyd[:, 0]), np.interp(c, fd, xyd[:, 1])]
    return np.array([base[np.argmin(((cx - q) ** 2).sum(1))] for q in p])
def prof(v):
    tt = np.arange(len(v) + 1) * 0.02
    D = np.r_[0.0, np.cumsum(v) * 0.02]
    return np.interp(QS * tt[-1], tt, D) / max(D[-1], 1e-6)
def frsd(t, fs, fe, fa, a):
    fe_u = fs + (fe - fs) % 1
    pr = prof(a)
    x, y = np.r_[0.0, pr, 1.0], np.r_[fs, fa, fe_u]
    c1, c0 = np.polyfit(x, y, 1)
    res = (y - (c0 + c1 * x)) * L[t]
    return res[1:-1].std(), c1 * L[t] / max((fe_u - fs) * L[t], 1)

import zlib
fn_unwrap = lambda f, ref: ref + ((np.asarray(f) - ref + 0.5) % 1 - 0.5)
MAPS = {}
fa_h = [fn_unwrap(np.array([r[f"f{int(q*100)}"] for q in QS], float), r.fraction_start) for _, r in hh.iterrows()]
tracks_h = hh.track.tolist()
def shaped(c, v, sig, tau, seed=7):
    if sig == 0:
        return v
    k = int(round(tau / 0.02))
    ker = np.exp(-0.5 * (np.arange(-3 * k, 3 * k + 1) / k) ** 2); ker /= np.sqrt((ker ** 2).sum())
    r = np.random.default_rng((zlib.crc32(c.encode()) + seed) % (2 ** 32))
    z = r.standard_normal(len(v) + 6 * k)
    s = np.convolve(z, ker, "same")[3 * k:3 * k + len(v)]
    return v * np.exp(sig * s)
uniq = np.unique(lapk)
rows = []
for tau in (1.5, 3.0, 6.0):
    for sig in (0.0, 0.02, 0.04, 0.06, 0.08, 0.10):
        if sig == 0 and tau != 3.0:
            continue
        sp_sh = [shaped(c, spd0[c], sig, tau) for c in ids]
        fr = np.array([frsd(t, a, b, f, s) for t, a, b, f, s in zip(tracks_h, fs, fe, fa_h, sp_sh)])
        Dsh = np.array([s.sum() * 0.02 for s in sp_sh])
        base = dict(tau=tau, sig=sig, fr_med=np.median(fr[:, 0]), fr_mean=fr[:, 0].mean(), fr_q75=np.percentile(fr[:, 0], 75),
                    c1_iqr=np.percentile(fr[:, 1], 75) - np.percentile(fr[:, 1], 25), Dratio_iqr_noLap=np.subtract(*np.percentile(0.995 * Dsh / span_a1, [75, 25])))
        for sd in (0.02, 0.025, 0.03):
            rr = []
            for rep in range(10):
                rng = np.random.default_rng(1000 + rep)
                e = pd.Series(rng.normal(0, sd, len(uniq)), index=uniq)
                f = 0.9953 * b_of(m_lap) * np.exp(e.reindex(lapk).to_numpy())
                Dp = f * Dsh; r = 0.995 * Dp / span_a1
                rr.append((np.median(r), np.percentile(r, 25), np.percentile(r, 75), v4b_delta(Dp)))
            rr = np.mean(rr, 0)
            rows.append(dict(base, sd=sd, med=rr[0], q25=rr[1], q75=rr[2], dv4b=rr[3]))
        print(rows[-1], flush=True)
G = pd.DataFrame(rows)
print(G.round(4).to_string())
G.to_csv(WORK / "calib3_grid.csv")
print("TARGETS: ratio med 1.0225 q25 0.9895 q75 1.0663 | fr_sd (A1 rows, test-only) med 2.27 mean 3.72 q75 4.24, c1 IQR 0.0130 | v4b delta -0.0026 (all rows), holdout non-exact target ~ -0.0019")

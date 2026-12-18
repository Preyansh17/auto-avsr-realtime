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

# ---- test-side statistics
sub = pd.read_csv(R / "preds/sub/sub_v4h_ts.csv").set_index("clip_id")
sub = sub[~sub.track.isin(UNSEEN)]
ch = pd.read_csv(R / "preds/test_chains/chains_test.csv")
ov = pd.read_csv(R / "preds/end_stack/overlap_detect.csv")
exact = set(ov.clip_id[ov.score >= 0.995])
touch_chain = set(ch.chain[ch.clip_id.isin(exact)])
touch = set(ch.clip_id[ch.chain.isin(touch_chain)]) | exact
tid = [c for c in sub.index if c in spd1]
Lt = sub.loc[tid, "track"].map(L).to_numpy()
span_t = ((sub.loc[tid, "fraction_end"] - sub.loc[tid, "fraction_start"]) % 1).to_numpy() * Lt
Dt = np.array([spd1[c].sum() * 0.02 for c in tid])
is_touch = np.array([c in touch for c in tid])
print("test seen clips", len(tid), "touching train", is_touch.sum(), "test-only", (~is_touch).sum())
def q(x):
    return [round(float(v), 4) for v in np.percentile(x, [25, 50, 75])]
res = {}
for nm, k in (("raw D", 1.0), ("0.995 D", 0.995)):
    r_to = k * Dt[~is_touch] / span_t[~is_touch]; r_tc = k * Dt[is_touch] / span_t[is_touch]
    print(f"test {nm}/v4h span: test-only q25/50/75 {q(r_to)}  touching {q(r_tc)}")
    res["test_only_" + nm] = q(r_to); res["touch_" + nm] = q(r_tc)
for nm, k in (("raw D", 1.0), ("0.995 D", 0.995)):
    print(f"holdout {nm}/A1 span: q {q(k * D / span_a1)}   /true span: q {q(k * D / span_true)}")
    res["holdout_" + nm] = q(k * D / span_a1)
# test-only mean-speed regression for the b(m) sanity check: audio mean speed per clip vs clip ref (span/T)
dur = np.array([(len(spd1[c]) - 1) * 0.02 for c in tid])

# ---- perturbation grid
rng = np.random.default_rng(12345)
uniq = np.unique(lapk)
grid = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08]
rows = []
for sd in grid:
    for rep in range(20):
        e = pd.Series(rng.normal(0, sd, len(uniq)), index=uniq)
        f = b_of(m_lap) * np.exp(e.reindex(lapk).to_numpy())
        Dp = f * D
        r = 0.995 * Dp / span_a1  # (matches the statistic with the 0.995 factor; raw D shifts all quantiles by 1/0.995)
        rr = Dp / span_a1
        rows.append(dict(sd=sd, rep=rep, med_raw=np.median(rr), q25_raw=np.percentile(rr, 25), q75_raw=np.percentile(rr, 75),
                         med_995=np.median(r), q25_995=np.percentile(r, 25), q75_995=np.percentile(r, 75), dv4b=v4b_delta(Dp)))
G = pd.DataFrame(rows)
S = G.groupby("sd").mean().drop(columns="rep"); S["dv4b_sd"] = G.groupby("sd").dv4b.std()
print(S.round(4).to_string())
# no-b(m) control (pure lognormal lap noise) and b(m)-only
print("b(m) alone (sd 0): median ratio raw", np.median(b_of(m_lap) * D / span_a1).round(4), "v4b delta", round(v4b_delta(b_of(m_lap) * D), 4))
print("clean v4b delta", round(v4b_delta(D), 4))
# exact-footage-rows correction to the v4b target: blend on rows whose base span is the truth, clean (holdout-like) audio
d_ex = v4b_delta(D, base_span=span_true, ret_clip=True)
ex_tw = pd.Series(d_ex).groupby(o0.track.to_numpy()).mean().mean()
print(f"v4b on exact-footage-like rows (base span = truth, clean audio): track-weighted delta {ex_tw:+.4f} per clip; x 638/7108 = {ex_tw * 638 / 7108:+.5f} seen-level")
res["v4b_exact_rows_delta_clip"] = float(ex_tw)
S.to_csv(WORK / "calib_grid.csv"); json.dump(res, open(WORK / "calib_stats.json", "w"))
np.save(WORK / "calib_lapm.npy", np.c_[uniq, lap_m.reindex(uniq).to_numpy()])

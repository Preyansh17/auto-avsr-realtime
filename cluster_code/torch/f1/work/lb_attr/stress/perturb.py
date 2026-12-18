import sys; sys.path.insert(0, "/scratch/pa2753/f1/work/lb_attr/stress")
"""usage: perturb.py name:sd:g:seed:shape_sd:tau [...]   writes WORK/npz/stress_<name>.npz (split==0 clips perturbed only)
speed' = speed * g * b(m_lap) * exp(e_lap)  [* exp(s_clip(t))],  e_lap ~ N(0, sd) per lap_id, s_clip = smooth GP (sd shape_sd, gaussian kernel tau s) per clip."""
import zlib
from common import *

def b_of(m):
    return (0.934 * m + 4.41) / (0.985 * m + 0.57)

fo = pd.read_csv(REPO / "splits/folds.csv").set_index("clip_id")
lm = np.load(WORK / "calib_lapm.npy")
lapm = {int(a): float(b) for a, b in lm}
Z = load_npz(SPEED_TEST)
(WORK / "npz").mkdir(exist_ok=True)
for spec in sys.argv[1:]:
    name, sd, g, seed, ssd, tau = spec.split(":")
    sd, g, seed, ssd, tau = float(sd), float(g), int(seed), float(ssd), float(tau)
    rng = np.random.default_rng(seed)
    laps = sorted(lapm)
    e = {l: rng.normal(0, sd) for l in laps}
    k = int(round(tau / 0.02))
    ker = np.exp(-0.5 * (np.arange(-3 * k, 3 * k + 1) / k) ** 2); ker /= np.sqrt((ker ** 2).sum())

    def fn(c, v):
        lap = int(fo.at[c, "lap_id"])
        v = v * g * b_of(lapm[lap]) * np.exp(e[lap])
        if ssd > 0:
            r = np.random.default_rng((zlib.crc32(c.encode()) + seed) % (2 ** 32))
            z = r.standard_normal(len(v) + 6 * k)
            s = np.convolve(z, ker, "same")[3 * k:3 * k + len(v)]
            v = v * np.exp(ssd * s)
        return v
    P = perturb(Z, fn)
    np.savez(WORK / f"npz/stress_{name}.npz", **P)
    # summary: per-clip scale distribution on holdout
    ids = [c for i, c in enumerate(Z["clip_ids"]) if Z["split"][i] == 0]
    ratio = np.array([b_of(lapm[int(fo.at[c, "lap_id"])]) * np.exp(e[int(fo.at[c, "lap_id"])]) * g for c in ids])
    print(f"{name}: sd {sd} g {g} seed {seed} shape_sd {ssd} tau {tau}; lap-scale factor median {np.median(ratio):.4f} q05/q95 {np.percentile(ratio, 5):.4f}/{np.percentile(ratio, 95):.4f}", flush=True)

"""PLAN 8.1.4 / 8.1b / 8.1a phase A instrument checks (usr2 env: numpy + av). No recipe ranking here.
  1 features for every reference clip, R0 (B70 real, MacBook), all B70 real, zs2 (far anchor); stage-count table
  2 activity threshold = 0.25 x p95 of pooled edge-smoothed inner-aperture velocity, 300 T_all clips by source share
  3 detector necessary checks (8.1a.1) on the 912 video-CTC-aligned real clips; audio-onset offsets (descriptive)
  4 spectrum check (8.1b.4): planted 3 / 5 / 8 Hz through the devcrop EMA, recovered within 0.5 Hz
  5 floors (8.1.4 #1): d0 = D(R0, T) inside the central 95 % of 200 sentence-disjoint split-half distances at n = |R0|;
    session / device / day floors (descriptive)
  6 separation (8.1.4 #2): CI of d(zs2) - d0 above 0, sentence bootstrap (R0 and zs2 resampled together)
  7 planted defects on R0 (8.1.4 #3, master doc 10.2): strong level above the split-half 95 % range, weak between d0 and strong
  8 conditional measure check (8.1b.7): sentence swap must raise the energy score (CI excluding 0); contrast only, no recipe values
Out: a32/instr/instr.json + summary.md (counts and distances only). Settings from a32/s0/decisions.json (ema_beta)."""
import collections, io, json, os, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
from common import SV, A32, jl, N, FPS, F1, F2, F3, F6  # noqa: E402

O = A32 / "instr"; O.mkdir(parents=True, exist_ok=True)
DEC = json.load(open(A32 / "s0/decisions.json")) if (A32 / "s0/decisions.json").exists() else {}
BETA = DEC.get("ema_beta"); NB = int(os.environ.get("A32_NBOOT", "2000")); RNG = np.random.default_rng(20261213)
RES, L = dict(settings=dict(ema_beta=BETA, nboot=NB)), ["# a32 phase A instrument checks (PLAN 8.1.4 / 8.1b / 8.1a)", ""]
FACT = {"F1": F1, "F2": F2, "F3": F3, "F6": F6}
src_of = lambda stem: "conv" if stem.startswith("real__") else "mac" if stem.startswith("s3") else "iph" if stem.startswith("v34") else "?"


def loadz(p):
    with np.load(p, allow_pickle=True) as z: return {k: z[k] for k in z.files}


# ------------------------------------------------------------------ 1 sets + raw series
refs = C.references(); allref = C.ref_rows()
b70 = [r for r in C.b70_runs()]
real_rows = [(r, x) for r in b70 if r["recipe"] == "real" for x in jl(r["rows"])]
R0 = [dict(id=x["sid"], sid=x["sid"], src=src_of(Path(x["npz_path"]).stem), npz=x["npz_path"], norm=N(x["transcript"]), words=x["words"])
      for r, x in real_rows]
R0mac = [c for c in R0 if c["src"] == "mac"]
gen = {}
for rec in ("zs2", "c4", "v7"):
    for r in b70:
        if r["recipe"] != rec: continue
        for x in jl(r["rows"]):
            if os.path.exists(x["npz_path"]) and x.get("valid", True):
                gen.setdefault(rec, []).append(dict(id=f"{rec}_{r['seed']}_{x['sid']}", sid=x["sid"], seed=r["seed"], npz=x["npz_path"],
                                                    norm=N(x["transcript"]), words=x["words"]))
raw_a = {}
for c in refs:
    if os.path.exists(c["npz"]):
        S = C.series(loadz(c["npz"]))
        if S is not None and not np.isnan(S["a"]).any(): raw_a[c["id"]] = S["a"]
cnt = collections.Counter(c["src"] for c in refs if c["id"] in raw_a)
wt = {c["id"]: C.SHARE[c["src"]] / cnt[c["src"]] for c in refs if c["id"] in raw_a}
THR = C.threshold(raw_a, weights=wt); RES["thr"] = THR
L += [f"Activity threshold (8.1b.3): 0.25 x p95 pooled velocity over 300 T_all clips = **{THR:.4f}** (per frame-step x 25; old ApNet rule 0.6653 is on a different scale).", ""]


def feats(rows):
    out, bad = [], collections.Counter()
    for c in rows:
        if not os.path.exists(c["npz"]): bad["npz missing"] += 1; continue
        d = C.features(loadz(c["npz"]), c["words"], THR, BETA)
        if "bad" in d: bad[d["bad"]] += 1; continue
        if d.get("bad_span"): bad["no activity span"] += 1
        out.append({**c, **d})
    return out, dict(bad)


FT, stage = {}, []
for name, rows in [("ref", refs), ("R0all", R0)] + [(k, v) for k, v in gen.items()]:
    FT[name], bad = feats(rows); stage.append((name, len(rows), len(FT[name]), bad))
T = {s: [c for c in FT["ref"] if c["src"] == s] for s in ("mac", "iph", "conv", "home")}
T["all"] = FT["ref"]; WT = {"all": [C.SHARE[c["src"]] / len(T[c["src"]]) for c in FT["ref"]]}
T["home1"] = [c for c in T["home"] if c.get("fold") == 1]; T["home2"] = [c for c in T["home"] if c.get("fold") == 2]
for s in ("all", "iph", "conv"): T[f"{s}_ho"] = [c for c in T[s] if not c.get("lora")]  # 8.1a.2 held-out (not S8b LoRA)
WT["all_ho"] = [C.SHARE[c["src"]] / sum(1 for x in T["all_ho"] if x["src"] == c["src"]) for c in T["all_ho"]]
T["s3"] = [c for c in T["mac"] if c["id"].startswith("s3__")]; T["s3ov"] = [c for c in T["mac"] if c["id"].startswith("s3ov__")]
FR0 = [c for c in FT["R0all"] if c["src"] == "mac"]
RES["stage"] = stage
L += ["## Stage counts (checklist item 6)", "", "| set | rows | features | dropped (reason: n) |", "|---|---|---|---|"]
L += [f"| {n} | {a} | {b} | {bd} |" for n, a, b, bd in stage]
L += ["", "References after B70-text exclusion: " + ", ".join(f"{s} {len(T[s])}" for s in ("mac", "iph", "conv", "home", "all")) +
      f"; held-out (not S8b LoRA) all / iph / conv: {len(T['all_ho'])} / {len(T['iph_ho'])} / {len(T['conv_ho'])}"
      f"; home fold 1 / 2: {len(T['home1'])} / {len(T['home2'])}. R0 (B70 real, MacBook): {len(FR0)} (expected 57).", ""]


# ------------------------------------------------------------------ 3 detector necessary checks (8.1a.1)
def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    def avg_rank(v):
        o = np.argsort(v); r = np.empty(len(v)); r[o] = np.arange(len(v)); s = np.sort(v)
        for u in np.unique(s):
            i = np.nonzero(v == u)[0]
            if len(i) > 1: r[i] = r[i].mean()
        return r
    return float(np.corrcoef(avg_rank(x), avg_rank(y))[0, 1])


ali = {r["id"]: r for r in jl(SV / "t2m2/align/video_align.jsonl") if r.get("words") and not r.get("missing")}
pool = {r["id"]: r for r in jl(SV / "t2m2/pool/pool.jsonl")}
det = collections.defaultdict(list)
for pid, a in ali.items():
    p = SV / f"t2m2/crops/npz/{pid}.npz"
    if not p.exists(): continue
    z = loadz(p); S = C.series(z)
    if S is None or np.isnan(S["a"]).any(): continue
    span, _, _ = C.activity(S["a"], THR)
    ctc0, ctc1 = a["words"][0][1], a["words"][-1][2] - 1
    src = {"s3": "mac", "s3ov": "mac", "v34": "iph", "real": "conv"}[pid.split("__")[0]]
    if span is None: det[src].append(dict(id=pid, none=True)); continue
    det[src].append(dict(id=pid, s=span[0], e=span[1], c0=ctc0, c1=ctc1, n=len(S["a"])))
dres = {}
for src, xs in det.items():
    ok = [x for x in xs if not x.get("none")]
    sp = spearman([x["e"] - x["s"] for x in ok], [x["c1"] - x["c0"] for x in ok])
    before = float(np.mean([x["s"] < x["c0"] for x in ok]))
    dres[src] = dict(n=len(xs), no_span=len(xs) - len(ok), spearman_span=sp, start_before_ctc=before,
                     med_ctc_start_minus_det=float(np.median([x["c0"] - x["s"] for x in ok])) / FPS,
                     med_det_end_minus_ctc_end=float(np.median([x["e"] - x["c1"] for x in ok])) / FPS,
                     pass_=bool(sp >= 0.7 and before >= 0.9))
# audio energy onset (pace13 rule) on a 200-clip sample, descriptive
try:
    import av
    def a_on(path):
        with av.open(path) as cc:
            if not cc.streams.audio: return None
            rs = av.AudioResampler(format="s16", layout="mono", rate=16000)
            x = np.concatenate([f.to_ndarray().reshape(-1) for fr in cc.decode(audio=0) for f in rs.resample(fr)]).astype(np.float32)
        n = 320; k = len(x) // n
        if k < 2: return None
        db = 10 * np.log10((x[:k * n].reshape(k, n) ** 2).mean(1) + 1e-6); on = np.nonzero(db > db.max() - 30)[0]
        return float(on[0] * 0.02)
    sample = [x for xs in det.values() for x in xs if not x.get("none")]
    sample = [sample[i] for i in RNG.choice(len(sample), size=min(200, len(sample)), replace=False)]
    lags = []
    for x in sample:
        v = pool.get(x["id"], {}).get("video")
        try: on = a_on(v) if v and os.path.exists(v) else None
        except Exception: on = None
        if on is not None: lags.append(on - x["s"] / FPS)
    dres["audio_onset_minus_det_start"] = dict(n=len(lags), median=float(np.median(lags)) if lags else None,
                                               p10=float(np.percentile(lags, 10)) if lags else None, p90=float(np.percentile(lags, 90)) if lags else None)
except Exception as e:
    dres["audio_onset_minus_det_start"] = dict(error=str(e)[:200])
RES["detector"] = dres
L += ["## Detector necessary checks (8.1a.1; pass = Spearman >= 0.7 and start before CTC in >= 90 %)", "",
      "| source | clips | no span | Spearman(span, CTC span) | start before CTC | median CTC start - detected (s) | median detected end - CTC end (s) | pass |",
      "|---" * 8 + "|"]
for s, d in dres.items():
    if "spearman_span" in d:
        L.append(f"| {s} | {d['n']} | {d['no_span']} | {d['spearman_span']:.3f} | {d['start_before_ctc']:.2f} | {d['med_ctc_start_minus_det']:.2f} | "
                 f"{d['med_det_end_minus_ctc_end']:.2f} | {'PASS' if d['pass_'] else 'FAIL'} |")
L += ["", f"Audio energy onset - detected start (s, descriptive, mouth normally leads 0.1-0.3 s): {dres['audio_onset_minus_det_start']}", ""]
F3_ok = all(d["pass_"] for d in dres.values() if "pass_" in d)

# ------------------------------------------------------------------ 4 spectrum check (8.1b.4)
spec = {}
for f0 in (3.0, 5.0, 8.0):
    t = np.arange(100) / FPS; x = 0.3 + 0.08 * np.sin(2 * np.pi * f0 * t) + RNG.normal(0, 0.005, len(t))
    if BETA:
        y = np.empty_like(x); y[0] = x[0]
        for i in range(1, len(x)): y[i] = (1 - BETA) * x[i] + BETA * y[i - 1]
    else: y = x
    got = C.spectrum_feats(y, (0, len(y) - 1), BETA)
    s3 = C.spectrum_feats(C.smooth3_edge(y), (0, len(y) - 1), BETA)
    spec[f0] = dict(peak=got.get("peak"), peak_with_3frame=s3.get("peak"), ok=bool(got and abs(got["peak"] - f0) <= 0.5))
RES["spectrum"] = spec
L += ["## Spectrum check (8.1b.4): planted modulation recovered within 0.5 Hz", "",
      f"EMA beta used: {BETA}. " + "; ".join(f"{f} Hz -> {d['peak']:.2f} Hz ({'ok' if d['ok'] else 'FAIL'}; with the old 3-frame filter "
                                              f"{d['peak_with_3frame']:.2f})" for f, d in spec.items()), ""]


# ------------------------------------------------------------------ 5 floors, 6 separation
def D(X, tname, fac):
    return C.factor_dist(X, T[tname], FACT[fac], WT.get(tname))[0]


def split_half(tname, fac, n, draws=200):
    pop = T[tname]; w = np.array(WT[tname]) / np.sum(WT[tname]) if tname in WT else None; out = []
    n = min(n, len(pop) // 2)  # small references (conv_ho): smaller draws, flagged as n_draw in the output
    for _ in range(draws):
        i = RNG.choice(len(pop), size=n, replace=False, p=w); s = [pop[j] for j in i]; txt = {c["norm"] for c in s}
        rest = [c for c in pop if c["norm"] not in txt]
        wr = [WT[tname][j] for j, c in enumerate(pop) if c["norm"] not in txt] if tname in WT else None
        out.append(C.factor_dist(s, rest, FACT[fac], wr)[0])
    return np.array(out)


TARGETS = ["all", "mac", "iph", "conv", "home", "all_ho", "iph_ho", "conv_ho"]; n0 = len(FR0)
floors, sep = {}, {}
gz = collections.defaultdict(list)
for c in FT.get("zs2", []): gz[c["sid"]].append(c)
r0_by = {c["sid"]: c for c in FR0}; sids = sorted(set(gz) | set(r0_by))
for tn in TARGETS:
    for fac in ("F1", "F2", "F3", "F6"):
        sh = split_half(tn, fac, n0); d0 = D(FR0, tn, fac)
        lo, hi = np.percentile(sh, [2.5, 97.5])
        floors[f"{tn}:{fac}"] = dict(d0=d0, sh_lo=float(lo), sh_med=float(np.median(sh)), sh_hi=float(hi), inside=bool(lo <= d0 <= hi),
                                     n_draw=min(n0, len(T[tn]) // 2))
        dfar = np.mean([D([c for c in FT["zs2"] if c["seed"] == s], tn, fac) for s in (1, 3, 5)]) if FT.get("zs2") else np.nan
        bs = []
        for _ in range(NB):
            dr = RNG.choice(sids, size=len(sids), replace=True)
            Xr = [c for s in dr for c in gz.get(s, [])]; Rr = [r0_by[s] for s in dr if s in r0_by]
            if len(Rr) < 5 or not Xr: continue
            bs.append(np.mean([D([c for c in Xr if c["seed"] == sd], tn, fac) for sd in (1, 3, 5)]) - D(Rr, tn, fac))
        lo2, hi2 = np.percentile(bs, [2.5, 97.5]) if bs else (np.nan, np.nan)
        sep[f"{tn}:{fac}"] = dict(d_far=float(dfar), d0=d0, diff=float(dfar - d0), ci=[float(lo2), float(hi2)], separated=bool(lo2 > 0))
    print("floors", tn, flush=True)
RES["floors"], RES["separation"] = floors, sep
desc = {}
for nm, a_, b_ in (("session s3 -> s3ov", "s3", "s3ov"), ("device mac -> iph", "mac", "iph"), ("day fold1 -> fold2", "home1", "home2")):
    for fac in ("F1", "F2", "F3", "F6"):
        vals = []
        for _ in range(200):
            i = RNG.choice(len(T[a_]), size=min(n0, len(T[a_])), replace=False); vals.append(C.factor_dist([T[a_][j] for j in i], T[b_], FACT[fac])[0])
        desc[f"{nm}:{fac}"] = dict(med=float(np.median(vals)), lo=float(np.percentile(vals, 2.5)), hi=float(np.percentile(vals, 97.5)))
RES["desc_floors"] = desc
L += ["## Floors and separation (8.1.4 #1, #2; D = mean standardised W1 over the factor's features)", "",
      "| target | factor | d0 = D(R0, T) | split-half 95 % [lo, med, hi] | d0 inside | d(zs2) | d(zs2) - d0 [95 % CI] | separated |", "|---" * 8 + "|"]
for k, f in floors.items():
    s = sep[k]; tn, fac = k.split(":")
    L.append(f"| {tn}{'' if f['n_draw'] == n0 else ' (n=%d)' % f['n_draw']} | {fac} | {f['d0']:.3f} | [{f['sh_lo']:.3f}, {f['sh_med']:.3f}, {f['sh_hi']:.3f}] | {'yes' if f['inside'] else 'NO'} | "
             f"{s['d_far']:.3f} | {s['diff']:+.3f} [{s['ci'][0]:+.3f}, {s['ci'][1]:+.3f}] | {'yes' if s['separated'] else 'NO'} |")
L += ["", "Descriptive real-vs-real shifts at n = |R0| (median [95 % range]): " +
      "; ".join(f"{k} {v['med']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}]" for k, v in desc.items()), ""]


# ------------------------------------------------------------------ 7 planted defects on R0
def blur(g, s):
    r = int(3 * s); k = np.exp(-0.5 * (np.arange(-r, r + 1) / s) ** 2); k /= k.sum(); g = g.astype(np.float64)
    g = np.apply_along_axis(lambda v: np.convolve(np.pad(v, r, mode="edge"), k, mode="valid"), 1, g)
    return np.apply_along_axis(lambda v: np.convolve(np.pad(v, r, mode="edge"), k, mode="valid"), 2, g)


def crf12(g):
    import av
    buf = io.BytesIO(); g8 = np.clip(np.rint(g.astype(np.float32)), 0, 255).astype(np.uint8)
    with av.open(buf, "w", format="mp4") as cc:
        st = cc.add_stream("libx264", rate=FPS); st.width, st.height, st.pix_fmt = 96, 96, "yuv420p"; st.options = {"crf": "12"}
        for f in g8:
            for p in st.encode(av.VideoFrame.from_ndarray(np.repeat(f[..., None], 3, 2), format="rgb24")): cc.mux(p)
        for p in st.encode(): cc.mux(p)
    buf.seek(0)
    with av.open(buf) as cc: return np.stack([fr.to_ndarray(format="gray") for fr in cc.decode(video=0)]).astype(np.float32)


def reindex(z, idx):
    idx = np.asarray(idx, int); out = dict(z)
    for k in ("points", "missing", "gray96", "aperture"):
        if k in z and np.ndim(z[k]) >= 1 and len(z[k]) == len(z["points"]): out[k] = z[k][idx]
    return out


def defect(z, name, c):
    n = len(z["points"]); a0, a1 = c["start"], c["end"]
    if name.startswith("retime"):
        k = float(name[6:]); m = int(round((a1 - a0 + 1) * k))
        return reindex(z, list(range(a0)) + [a0 + int(i / k) for i in range(m)] + list(range(a1 + 1, n)))
    if name.startswith("lead"): return reindex(z, [0] * int(round(float(name[4:]) * FPS)) + list(range(n)))
    if name.startswith("tail"): return reindex(z, list(range(min(n, a1 + 1 + int(round(float(name[4:]) * FPS))))))
    if name == "stutter5": return reindex(z, [t - 1 if t % 5 == 4 else t for t in range(n)])
    if name == "shuffle":
        p = list(range(a0, a1 + 1)); RNG.shuffle(p); return reindex(z, list(range(a0)) + p + list(range(a1 + 1, n)))
    out = dict(z)
    if name.startswith("amp"):
        k = float(name[3:]); P = z["points"].astype(np.float64).copy(); mid = (P[:, 22] + P[:, 26]) / 2
        P[:, 22] = mid + k * (P[:, 22] - mid); P[:, 26] = mid + k * (P[:, 26] - mid); out["points"] = P
    elif name.startswith("blur"): out["gray96"] = blur(z["gray96"], float(name[4:]))
    elif name.startswith("contrast"):
        g = z["gray96"].astype(np.float64); m = g.mean(axis=(1, 2), keepdims=True); out["gray96"] = np.clip(m + float(name[8:]) * (g - m), 0, 255)
    elif name.startswith("bright"): out["gray96"] = np.clip(z["gray96"].astype(np.float64) + float(name[6:]), 0, 255)
    elif name == "crf12": out["gray96"] = crf12(z["gray96"])
    return out


DEFECTS = {  # name: (target factor, weak, strong)
    "retime": ("F3", "retime1.2", "retime1.46"), "lead": ("F3", "lead0.25", "lead0.5"), "tail": ("F3", "tail0.3", "tail0.1"),
    "amplitude": ("F2", "amp1.12", "amp1.25"), "stutter": ("F2", None, "stutter5"), "shuffle": ("F2", None, "shuffle"),
    "blur": ("F1", "blur1", "blur3"), "contrast": ("F1", "contrast0.85", "contrast0.75"), "bright": ("F1", "bright12", "bright24"),
    "crf12": (None, None, "crf12")}
r0c = {c["sid"]: c for c in FR0 if "start" in c}; r0rows = {c["sid"]: c for c in R0mac}
dfx, dres7 = {}, {}
for fam, (fac, weak, strong) in DEFECTS.items():
    for lvl in (weak, strong):
        if lvl is None: continue
        X = []
        for sid, c in r0c.items():
            try:
                d = C.features(defect(loadz(r0rows[sid]["npz"]), lvl, c), r0rows[sid]["words"], THR, BETA)
                if "bad" not in d: X.append(d)
            except Exception as e:
                print("defect fail", lvl, sid, str(e)[:120], flush=True)
        dfx[lvl] = {f"{tn}:{f}": D(X, tn, f) for tn in ("all", "mac") for f in ("F1", "F2", "F3", "F6")}
        dfx[lvl]["n"] = len(X)
        if not X: dfx[lvl] = {k: np.nan for k in dfx[lvl]} | {"n": 0}
        if lvl == "shuffle" and X:
            dfx[lvl]["perframe_open_p95_shift"] = C.factor_dist(X, FR0, ["open_p95", "open_p5"])[0]
            dfx[lvl]["velocity_shift"] = C.factor_dist(X, FR0, ["speed_act", "nvel", "band27", "centroid"])[0]
    print("defect", fam, flush=True)
for fam, (fac, weak, strong) in DEFECTS.items():
    for tn in ("all", "mac"):
        if dfx[strong]["n"] == 0:
            dres7[f"{fam}:{tn}"] = dict(factor=fac, strong=np.nan, weak=None, sh_hi=np.nan, d0=np.nan, pass_=False, others_beyond_floor=["n/a: defect failed"]); continue
        if fac is None:  # crf12: every factor must stay inside the split-half range
            dres7[f"{fam}:{tn}"] = dict(pass_=all(dfx[strong][f"{tn}:{f}"] <= floors[f"{tn}:{f}"]["sh_hi"] for f in ("F1", "F2", "F3")),
                                        vals={f: dfx[strong][f"{tn}:{f}"] for f in ("F1", "F2", "F3")}); continue
        hi, d0 = floors[f"{tn}:{fac}"]["sh_hi"], floors[f"{tn}:{fac}"]["d0"]; s = dfx[strong][f"{tn}:{fac}"]
        w = dfx[weak][f"{tn}:{fac}"] if weak else None
        ok = s > hi and (w is None or d0 < w < s)
        others = {f: dfx[strong][f"{tn}:{f}"] for f in ("F1", "F2", "F3") if f != fac}
        dres7[f"{fam}:{tn}"] = dict(factor=fac, strong=s, weak=w, sh_hi=hi, d0=d0, pass_=bool(ok),
                                    others_beyond_floor=[f for f, v in others.items() if v > floors[f"{tn}:{f}"]["sh_hi"]])
RES["defects"], RES["defect_checks"] = dfx, dres7
L += ["## Planted defects on R0 (8.1.4 #3): strong > split-half 97.5 %, weak between d0 and strong", "",
      "| defect | target | factor | d0 | weak | strong | split-half hi | pass | other factors beyond floor |", "|---" * 9 + "|"]
for k, d in dres7.items():
    fam, tn = k.split(":")
    if "factor" in d:
        wk = "-" if d["weak"] is None else "%.3f" % d["weak"]
        L.append(f"| {fam} | {tn} | {d['factor']} | {d['d0']:.3f} | {wk} | {d['strong']:.3f} | {d['sh_hi']:.3f} | "
                 f"{'PASS' if d['pass_'] else 'FAIL'} | {', '.join(d['others_beyond_floor']) or '-'} |")
    else:
        L.append(f"| {fam} | {tn} | none | - | - | " + ", ".join(f"{f} {v:.3f}" for f, v in d["vals"].items()) + f" | - | {'PASS' if d['pass_'] else 'FAIL'} | - |")
if "shuffle" in dfx:
    L += ["", f"Frame shuffle (§9.6 item 2): per-frame opening shift {dfx['shuffle'].get('perframe_open_p95_shift', float('nan')):.3f} vs "
              f"velocity / spectrum shift {dfx['shuffle'].get('velocity_shift', float('nan')):.3f} (D units vs clean R0)."]
L += [""]

# ------------------------------------------------------------------ 8 conditional measure: sentence swap (8.1b.7)
allA = np.concatenate([raw_a[k] for k in raw_a]); MU, SDA = float(allA.mean()), float(allA.std())


def psi(npz, c):
    a = C.series(loadz(npz))["a"]; s0, s1 = c["start"], c["end"]; x = a[s0:s1 + 1]
    return (np.interp(np.linspace(0, len(x) - 1, 64), np.arange(len(x)), x) - MU) / SDA


def es(xs, y):
    m = len(xs); t1 = np.mean([np.linalg.norm(x - y) for x in xs])
    t2 = sum(np.linalg.norm(xs[i] - xs[j]) for i in range(m) for j in range(m) if i != j) / (2 * m * (m - 1)) if m > 1 else 0.0
    return t1 - t2


real_psi = {}
for c in FT["R0all"]:
    if "start" in c:
        real_psi[c["sid"]] = psi(c["npz"], c)
cond = {}
for rec in ("zs2", "c4", "v7"):
    G = collections.defaultdict(list)
    for c in FT.get(rec, []):
        if "start" in c: G[c["sid"]].append(psi(c["npz"], c))
    ss = [s for s in G if s in real_psi and len(G[s]) >= 2]
    if len(ss) < 10: continue
    diffs = []
    for s in ss:
        others = [o for o in ss if o != s]; sw = [es(G[s], real_psi[o]) for o in RNG.choice(others, size=min(20, len(others)), replace=False)]
        diffs.append(np.mean(sw) - es(G[s], real_psi[s]))
    diffs = np.array(diffs); bs = diffs[RNG.integers(0, len(diffs), (NB, len(diffs)))].mean(1)
    cond[rec] = dict(n=len(ss), swap_minus_correct=float(diffs.mean()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                     pass_=bool(np.percentile(bs, 2.5) > 0))
RES["conditional_swap"] = cond
L += ["## Conditional measure check (8.1b.7): energy score with the real take of another sentence minus the correct real take", "",
      "Contrast only (no recipe-level energy scores reported in phase A). Pass = CI above 0.", ""] + \
     [f"- {rec}: n {d['n']}, swap - correct {d['swap_minus_correct']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}] -> {'PASS' if d['pass_'] else 'FAIL'}"
      for rec, d in cond.items()] + [""]

# ------------------------------------------------------------------ verdict per factor
verdict = {}
for fac in ("F1", "F2", "F3"):
    sep_ok = all(sep[f"{tn}:{fac}"]["separated"] for tn in ("all", "mac"))
    dfam = [k for k, d in dres7.items() if d.get("factor") == fac]
    def_ok = all(dres7[k]["pass_"] for k in dfam)
    verdict[fac] = dict(separated=sep_ok, defects=def_ok, detector=F3_ok if fac == "F3" else None,
                        valid=bool(sep_ok and def_ok and (F3_ok if fac == "F3" else True)))
verdict["crf12"] = all(d["pass_"] for k, d in dres7.items() if k.startswith("crf12"))
verdict["spectrum"] = all(d["ok"] for d in spec.values())
verdict["conditional"] = {k: v["pass_"] for k, v in cond.items()}
RES["verdict"] = verdict
L += ["## Verdict (automatic part of phase A; F3 stays provisional until the manual detector check, 8.1a.1)", "",
      "| factor | separated (T_all, T_mac) | planted defects | detector necessary checks | valid for ranking |", "|---|---|---|---|---|"]
L += [f"| {f} | {v['separated']} | {v['defects']} | {'-' if v['detector'] is None else v['detector']} | **{v['valid']}** |" for f, v in verdict.items() if isinstance(v, dict) and "valid" in v]
L += ["", f"crf-12 round trip inside the floor: {verdict['crf12']}; spectrum check: {verdict['spectrum']}; sentence-swap check: {verdict['conditional']}", ""]
json.dump(RES, open(O / "instr.json", "w"), indent=1, default=float)
(O / "summary.md").write_text("\n".join(L) + "\n"); print("\n".join(L))

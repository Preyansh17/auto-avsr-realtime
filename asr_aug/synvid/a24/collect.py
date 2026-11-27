"""A24 results table (PLAN.md 7.8 / S9): one row per run, metrics vs the G5 zero-shot baseline and real heldout30.
devcrop env (numpy, cv2). usage: collect.py [out.md]   (runs listed in RUNS; missing runs are shown as pending)
Per run (30 heldout30 sentences):
  readability  mean per-clip WER capped at 1 (USR 2.0 judge, g5/a/judge.jsonl)
  sharp        G4 sharpness ratio vs real (verdict); range / speed / spw = ApNet likeness (verdict)
  contrast_D   median std of the 96x96 grey mouth crop (devcrop npz gray96[4:92, 4:92]) = what the judge sees
  lap_D        median Laplacian variance of the same crop
  mouth_px     median mouth-corner distance in the generated 768 frame (devcrop points 8 / 14)
  scale        median devcrop affine scale (smaller = more face pixels squeezed into the 96 crop)
Noise: SD over the seed runs (baseline seed 1, S4 seeds 3, 5) per metric. Lead (PLAN 7.5): metric moves toward real by
> 2 SD, readability not worse by > 2 SD. Real values: readability from the verdict, likeness from g4_report sets.real_a, contrast / lap from
the real clips' devcrop npz (t2m2/crops/npz)."""
import json, os, sys
from statistics import median, pstdev, mean
import numpy as np, cv2

SV = "/scratch/pa2753/synvid"; A = f"{SV}/a24"
GW = np.array([0.2989, 0.587, 0.114], np.float32)
K = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], np.float32)
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []
BASE = f"{SV}/a21/ltx"
SEEDS = [BASE, f"{A}/s4/seed3", f"{A}/s4/seed5"]
RUNS = [("G5 zero-shot (seed 1)", BASE, "-"), ("S4 seed 3", f"{A}/s4/seed3", "seed"), ("S4 seed 5", f"{A}/s4/seed5", "seed"),
        ("S4 iPhone first frames", f"{A}/s4/iphone", "frame source"),
        ("S5 artic", f"{A}/s5/artic", "prompt: large mouth movements"), ("S5 detail", f"{A}/s5/detail", "prompt: sharp/detail"),
        ("S5 minimal", f"{A}/s5/minimal", "prompt: sentence only"),
        ("K1a one-stage", f"{A}/k/k1a", "one-stage 768"), ("K1b 1536->768", f"{A}/k/k1b", "stage 1 at 768"),
        ("K1c HQ", f"{A}/k/k1c", "HQ two-stage"), ("K2 neg", f"{A}/k/k2", "neg prompt minus timing terms"),
        ("K3 auto-dur", f"{A}/k/k3", "DurationHead"), ("K4 24 fps", f"{A}/k/k4", "24 fps"),
        ("K5 CFG 2", f"{A}/k/k5cfg2", "video CFG 2.0"), ("K5 CFG 4", f"{A}/k/k5cfg4", "video CFG 4.0"),
        ("K5 STG 0", f"{A}/k/k5stg0", "STG off"), ("K5 rescale .45", f"{A}/k/k5resc045", "rescale 0.45"),
        ("K6 CRF 0", f"{A}/k/k6", "lossless first frame"), ("K7 guide .3", f"{A}/k/k7s03", "open-mouth guides 0.3"),
        ("K7 guide .6", f"{A}/k/k7s06", "open-mouth guides 0.6"), ("K8 a2v/v2a 5", f"{A}/k/k8hi", "coupling 5.0"),
        ("K8 a2v/v2a 1.5", f"{A}/k/k8lo", "coupling 1.5"), ("K9 dLoRA .5", f"{A}/k/k9s05", "distilled LoRA 0.5"),
        ("K9 dLoRA .75", f"{A}/k/k9s075", "distilled LoRA 0.75"), ("K10 enhance", f"{A}/k/k10", "Gemma prompt rewrite")]
RUNS += [("C1 artic+CRF0", f"{A}/c/c1_s1", "artic prompt + CRF 0"), ("C2 C1+one-stage", f"{A}/c/c2_s1", "C1 + one-stage"), ("C3 S8b+artic+CRF0", f"{A}/c/c3_s1", "S8b LoRA + artic + CRF 0"), ("C4 S8b+one-stage", f"{A}/c/c4_s1", "S8b LoRA + one-stage")]
RUNS += [(f"S8{x} vidonly {y} step {s}", f"{A}/s8/gen_{y}_s{s}", f"LoRA {y} ({'841' if y == 'all' else '359 iPhone'} clips)") for x, y in (("a", "all"), ("b", "iphone")) for s in (1000, 2000)]
# extra seeds per config (PLAN 7.9): label -> [dirs]; the config row is the mean over seed 1 + these
EXTRA = {"S5 artic": [f"{A}/s5/artic_s3", f"{A}/s5/artic_s5"], "K5 CFG 4": [f"{A}/k/k5cfg4_s3", f"{A}/k/k5cfg4_s5"],
         "K6 CRF 0": [f"{A}/k/k6_s3", f"{A}/k/k6_s5"], "K1a one-stage": [f"{A}/k/k1a_s3", f"{A}/k/k1a_s5"],
         "C1 artic+CRF0": [f"{A}/c/c1_s3", f"{A}/c/c1_s5"], "C2 C1+one-stage": [f"{A}/c/c2_s3", f"{A}/c/c2_s5"], "C3 S8b+artic+CRF0": [f"{A}/c/c3_s3", f"{A}/c/c3_s5"], "C4 S8b+one-stage": [f"{A}/c/c4_s3", f"{A}/c/c4_s5"],
         **{f"S8{x} vidonly {y} step 2000": [f"{A}/s8/gen_{y}_s2000_seed{sd}" for sd in (3, 5)] for x, y in (("a", "all"), ("b", "iphone"))}}
METRICS = ["readability", "sharp", "contrast_D", "lap_D", "mouth_px", "scale", "range", "speed", "spw"]


def lap(g):
    return float(cv2.filter2D(g, cv2.CV_32F, K)[1:-1, 1:-1].var())


def crop_stats(z):
    ok = ~z["missing"].astype(bool); g = z["gray96"][ok].astype(np.float32)[:, 4:92, 4:92]
    pts = z["points"][ok]; mp = np.linalg.norm(pts[:, 14] - pts[:, 8], axis=1)
    sc = [float(np.sqrt(abs(np.linalg.det(m[:, :2].astype(np.float64))))) for m in z["matrix"][ok]]
    return dict(contrast_D=float(np.median(g.std(axis=(1, 2)))), lap_D=float(np.median([lap(x) for x in g])),
                mouth_px=float(np.nanmedian(mp)), scale=float(np.median(sc)))


def run_metrics(G):
    v = f"{G}/g5/verdict.json"
    if not os.path.exists(v):
        return None
    v = json.load(open(v)); J = {r["take_id"]: r["wer_cap1"] for r in jl(f"{G}/g5/a/judge.jsonl")}
    per = []
    for sid in sorted(J):
        p = f"{G}/npz/{sid}.npz"
        if os.path.exists(p):
            per.append(crop_stats(np.load(p, allow_pickle=True)))
    m = dict(readability=v["readability"], sharp=v["sharp"], range=v["likeness"]["range"], speed=v["likeness"]["speed"],
             spw=v["likeness"]["spw"], n=v["judged"], yield_sentences=v["yield_sentences"], per_clip=J)
    for k in ("contrast_D", "lap_D", "mouth_px", "scale"):
        m[k] = float(median([r[k] for r in per])) if per else None
    return m


def real_metrics():
    g4 = json.load(open(f"{BASE}/g5/g4_report.json")); ra = jl(f"{SV}/t2m2/g4/a/items.jsonl")
    per = [crop_stats(np.load(f"{SV}/t2m2/crops/npz/{r['real_id']}.npz", allow_pickle=True)) for r in ra]
    v = json.load(open(f"{BASE}/g5/verdict.json"))
    return dict(readability=v["real_readability"], sharp=1.0, contrast_D=median([r["contrast_D"] for r in per]),
                lap_D=median([r["lap_D"] for r in per]), mouth_px=None, scale=median([r["scale"] for r in per]),
                **{k: float(g4["sets"]["real_a"]["likeness"][k]) for k in ("range", "speed", "spw")})


res = {lab: run_metrics(G) for lab, G, _ in RUNS}
nseed = {lab: 1 for lab, _, _ in RUNS}
for lab, ds in EXTRA.items():
    ms = [m for m in [res.get(lab)] + [run_metrics(d) for d in ds] if m]
    if len(ms) > 1:
        res[lab] = dict(ms[0], **{k: float(mean([m[k] for m in ms])) for k in METRICS + ["n"] if all(m[k] is not None for m in ms)})
        nseed[lab] = len(ms)
real = real_metrics()
seed = [res[lab] for lab, G, _ in RUNS if G in SEEDS and res[lab]]
sd = {k: (pstdev([s[k] for s in seed]) if len(seed) >= 2 and all(s[k] is not None for s in seed) else None) for k in METRICS}
base = {k: (float(mean([x[k] for x in seed])) if seed and all(x[k] is not None for x in seed) else None) for k in METRICS} if len(seed) >= 3 else res[RUNS[0][0]]


def verdict(m, lab):
    if not m or not base or len(seed) < 3 or lab in [l for l, G, _ in RUNS if G in SEEDS]:
        return ""
    # 3-seed config vs 3-seed baseline mean: 2 SD x sqrt(2/3); a seed-1 run vs seed-1 G5 (same initial noise): 2 SD
    f2, b = ((2 / 3) ** 0.5, base) if nseed[lab] >= 3 else (1.0, res[RUNS[0][0]])
    out = []
    for k in METRICS:
        if k == "readability" or m[k] is None or sd[k] in (None, 0) or real.get(k) is None:
            continue
        d = m[k] - b[k]
        if abs(d) > 2 * sd[k] * f2 and abs(m[k] - real[k]) < abs(b[k] - real[k]):
            out.append(f"{k}+")
    dr = m["readability"] - b["readability"]
    if sd["readability"] and dr < -2 * sd["readability"] * f2:
        out.append("READ+")
    if sd["readability"] and dr > 2 * sd["readability"] * f2:
        out.append("read-WORSE")
    return " ".join(out)


f = lambda x, d=3: "" if x is None else (f"{x:.{d}f}" if isinstance(x, float) else str(x))
L = ["| run | change | n | readability | sharp | contrast_D | lap_D | mouth px | scale | range | speed | s/word | lead |",
     "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
     "| real heldout30 | - | 30 | " + " | ".join(f(real[k], 3 if k not in ("lap_D", "contrast_D", "mouth_px") else 1) for k in METRICS) + " | |"]
for lab, G, ch in RUNS:
    m = res[lab]
    if m is None:
        L.append(f"| {lab} | {ch} | pending | | | | | | | | | | |"); continue
    L.append(f"| {lab} | {ch}{' (' + str(nseed[lab]) + ' seeds)' if nseed[lab] > 1 else ''} | {m['n']:.0f} | " + " | ".join(f(m[k], 3 if k not in ("lap_D", "contrast_D", "mouth_px") else 1) for k in METRICS)
             + f" | {verdict(m, lab)} |")
L.append("| **zero-shot 3-seed mean** | baseline for leads | | " + " | ".join(f(base[k], 3 if k not in ("lap_D", "contrast_D", "mouth_px") else 1) for k in METRICS) + " | |")
L.append("| seed SD (3 seeds) | | | " + " | ".join(f(sd[k], 3 if k not in ("lap_D", "contrast_D", "mouth_px") else 1) for k in METRICS) + " | |")
md = "\n".join(L) + "\n"
print(md)
out = sys.argv[1] if len(sys.argv) > 1 else f"{A}/results.md"
open(out, "w").write(md)
json.dump(dict(real=real, sd=sd, runs={lab: (dict(m, per_clip=None) if m else None) for lab, _, _ in RUNS},
               per_clip={lab: m["per_clip"] for lab, _, _ in RUNS if (m := res[lab])}), open(out[:-3] + ".json", "w"), indent=1)

"""A24 report question (2026-11-25): is lip-reader WER worse for generated clips whose mouth speed is close to the
real clip's? Every valid heldout30 clip of C4, V5 (auto-duration), endsil 0.6 / 1.0, seeds 1/3/5: speed_act (as
speed_pair.py: 95th pct ApNet mouth-opening velocity inside the active span) / the real clip's, and the judge WER
(wer_cap1, USR 2.0 zero-shot). Pooled bins + within-sentence comparison. CPU, usr2 env (torch). Cluster only.
-> a24/report/speed_wer.json (per clip) and stdout summary. 0 GPU, read-only on existing runs."""
import json, os, importlib.util, random
import numpy as np, torch
SV = "/scratch/pa2753/synvid"; A = f"{SV}/a24"; O = f"{A}/report"
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
RUNS = {"C4": f"{A}/c/c4_s{{s}}", "V5 auto-duration": f"{A}/v/v5_s{{s}}", "endsil 0.6": f"{A}/v/es06_s{{s}}", "endsil 1.0": f"{A}/v/es10_s{{s}}"}
sp_ = importlib.util.spec_from_file_location("g4mod", f"{SV}/t2m2/code/g4.py"); g4 = importlib.util.module_from_spec(sp_); sp_.loader.exec_module(g4)
st = torch.load(f"{SV}/t2m2/g4/apnet.pth", map_location="cpu"); M = g4.ApNet(); M.load_state_dict(st["m"]); M.eval()
MU, SD = st["mu"], st["sd"]; THR = json.load(open(f"{SV}/a21/ltx/g5/g4_report.json"))["thr_speed"]
def speed_act(npz):
    fr = g4.u8(npz); ap = np.convolve(g4.aperture_series(M, MU, SD, fr, "cpu"), np.ones(3) / 3, mode="same")
    v = np.abs(np.diff(ap)) * 25; act = np.nonzero(v > THR)[0]
    return float(np.percentile(v[act[0]:act[-1] + 1], 95)) if len(act) else float("nan")
real_id = {r["sid"]: r["real_id"] for r in jl(f"{SV}/t2m2/g4/a/items.jsonl")}
rsp = {sid: speed_act(f"{SV}/t2m2/crops/npz/{rid}.npz") for sid, rid in real_id.items()}
rows = []
for name, pat in RUNS.items():
    for s in (1, 3, 5):
        d = pat.format(s=s); W = {r["take_id"]: r["wer_cap1"] for r in jl(f"{d}/g5/a/judge.jsonl")}
        for r in jl(f"{d}/g5/a/rows.jsonl"):
            if r.get("valid", True) and os.path.exists(r["npz_path"]) and r["sid"] in W:
                g = speed_act(r["npz_path"]); rows.append(dict(run=name, seed=s, sid=r["sid"], wer=W[r["sid"]], sp=g, real=rsp[r["sid"]], ratio=g / rsp[r["sid"]]))
json.dump(rows, open(f"{O}/speed_wer.json", "w"), indent=0)
R = [r for r in rows if r["ratio"] == r["ratio"]]
print(f"clips {len(R)} (of {len(rows)}); real speed median {np.median(list(rsp.values())):.2f}")
print("\nper run (3 seeds): n | mean WER | median speed ratio | share within +-10% of real | mean WER of those | WER 0 count")
for name in RUNS:
    x = [r for r in R if r["run"] == name]; near = [r for r in x if abs(np.log(r["ratio"])) < np.log(1.1)]
    print(f"  {name:17s} {len(x):3d} | {np.mean([r['wer'] for r in x]):.3f} | {np.median([r['ratio'] for r in x]):.2f} | {len(near):3d} | "
          f"{(np.mean([r['wer'] for r in near]) if near else float('nan')):.3f} | {sum(r['wer'] == 0 for r in x)}")
print("\npooled, by speed ratio (generated / real): n | mean WER | WER 0 share")
for lo, hi in [(0, .7), (.7, .8), (.8, .9), (.9, 1.1), (1.1, 9)]:
    x = [r for r in R if lo <= r["ratio"] < hi]
    if x: print(f"  {lo:.1f}-{hi:.1f}: {len(x):3d} | {np.mean([r['wer'] for r in x]):.3f} | {np.mean([r['wer'] == 0 for r in x]):.2f}")
def rk(a): return np.argsort(np.argsort(a)).astype(float)
pr = np.array([abs(np.log(r["ratio"])) for r in R]); w = np.array([r["wer"] for r in R])
print(f"\nSpearman(|log ratio|, WER) pooled: {np.corrcoef(rk(pr), rk(w))[0, 1]:+.3f}  (negative = clips nearer real speed read WORSE)")
# within sentence: demean by sentence, then correlate (removes sentence difficulty)
by = {}
for r in R: by.setdefault(r["sid"], []).append(r)
dp, dw = [], []
for sid, x in by.items():
    if len(x) < 2: continue
    mp = np.mean([abs(np.log(r["ratio"])) for r in x]); mw = np.mean([r["wer"] for r in x])
    dp += [abs(np.log(r["ratio"])) - mp for r in x]; dw += [r["wer"] - mw for r in x]
print(f"within-sentence Pearson(|log ratio|, WER), {len(by)} sentences: {np.corrcoef(dp, dw)[0, 1]:+.3f}")
# per sentence: nearest-to-real clip vs slowest clip, WER difference, bootstrap over sentences
d = []
for sid, x in by.items():
    if len(x) < 2: continue
    near = min(x, key=lambda r: abs(np.log(r["ratio"]))); slow = min(x, key=lambda r: r["ratio"])
    if near is not slow: d.append(near["wer"] - slow["wer"])
rg = random.Random(0); bs = sorted(np.mean([d[rg.randrange(len(d))] for _ in d]) for _ in range(10000))
print(f"per sentence, WER(clip nearest real speed) - WER(slowest clip): {np.mean(d):+.3f} [{bs[250]:+.3f}, {bs[9750]:+.3f}], {len(d)} sentences")

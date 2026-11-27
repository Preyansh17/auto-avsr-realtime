"""A24 7.13 P2: does fine detail change what USR 2.0 reads? CPU prep, then judge (detail13.sbatch). devcrop/usr2 env.
Works on the 96x96 grey judge crops (what the judge sees), conf40 sentences:
  real_blurC4  real crops Gaussian-blurred so median sharpness (g4 lapvar) / real = C4's (mean over C4 seeds 1/3/5)
  real_blur045 same, ratio 0.45
  c4_sN_sharp  C4 seed N crops (N = 1, 3, 5) unsharp-masked (sigma 1) so median sharpness / real = 1.0
Each condition: a24/detail13/<cond>/a/{clips/*.mp4 (crf 12, as g4 realref), rows.jsonl}, npz/; report.json has the
chosen sigma / amount and the achieved ratio. Readability = mean judge wer_cap1 (read by detail13_report).
usage: detail13.py prep | report"""
import json, os, sys
from statistics import mean, median
import importlib.util
import numpy as np
from scipy.ndimage import gaussian_filter  # cv2 needs libGL, missing on compute nodes

SV = "/scratch/pa2753/synvid"; A = f"{SV}/a24"; O = f"{A}/detail13"
os.environ.setdefault("T2M2_G4", f"{A}/conf/g4")
sp_ = importlib.util.spec_from_file_location("g4mod", f"{SV}/t2m2/code/g4.py"); g4 = importlib.util.module_from_spec(sp_); sp_.loader.exec_module(g4)
jl = g4.jl
REAL = jl(f"{A}/conf/g4/real_a/rows.jsonl")
C4 = {s: f"{A}/conf/c4_s{s}" for s in (1, 3, 5)}


def lv(clips):
    return median(g4.lapvar(f) for f in clips)


def blur(fr, s):
    return np.clip(np.rint(gaussian_filter(fr.astype(np.float32), (0, s, s))), 0, 255).astype(np.uint8) if s > 0 else fr


def sharpen(fr, a):
    f = fr.astype(np.float32)
    return np.clip(np.rint(f + a * (f - gaussian_filter(f, (0, 1.0, 1.0)))), 0, 255).astype(np.uint8)


def search(clips, fn, target, ref, lo, hi):  # monotone bisection on the parameter for lapvar ratio = target
    for _ in range(18):
        mid = (lo + hi) / 2; r = lv([fn(c, mid) for c in clips]) / ref
        if (r > target) == (fn is blur):
            lo = mid
        else:
            hi = mid
    p = (lo + hi) / 2
    return p, lv([fn(c, p) for c in clips]) / ref


def emit(cond, rows, frames):
    d = f"{O}/{cond}"; os.makedirs(f"{d}/a/clips", exist_ok=True); os.makedirs(f"{d}/npz", exist_ok=True); out = []
    for r, fr in zip(rows, frames):
        mp4 = f"{d}/a/clips/{r['sid']}.mp4"; npz = f"{d}/npz/{r['sid']}.npz"
        g4.write_mp4(fr, mp4); np.savez(npz, gray96=fr.astype(np.float16), missing=np.zeros(len(fr), bool))
        out.append(dict(sid=r["sid"], take_id=r["sid"], video_path=mp4, npz_path=npz, transcript=r["transcript"], words=r["words"], valid=True))
    open(f"{d}/a/rows.jsonl", "w").write("".join(json.dumps(x) + "\n" for x in out))


if sys.argv[1] == "prep":
    real = [g4.u8(r["npz_path"]) for r in REAL]; ref = lv(real); rep = dict(real_sharp=ref)
    c4rows = {s: [r for r in jl(f"{G}/g5/a/rows.jsonl") if r.get("valid", True)] for s, G in C4.items()}
    c4 = {s: [g4.u8(r["npz_path"]) for r in c4rows[s]] for s in C4}
    rep["c4_ratio"] = {s: lv(c4[s]) / ref for s in C4}; tC4 = mean(rep["c4_ratio"].values())
    for cond, t in (("real_blurC4", tC4), ("real_blur045", 0.45)):
        s, r = search(real, blur, t, ref, 0.0, 3.0); rep[cond] = dict(target=t, sigma=s, ratio=r)
        emit(cond, REAL, [blur(c, s) for c in real]); print(cond, rep[cond], flush=True)
    for k in C4:
        a, r = search(c4[k], sharpen, 1.0, ref, 0.0, 6.0); rep[f"c4_s{k}_sharp"] = dict(target=1.0, amount=a, ratio=r)
        emit(f"c4_s{k}_sharp", c4rows[k], [sharpen(c, a) for c in c4[k]]); print(k, rep[f"c4_s{k}_sharp"], flush=True)
    json.dump(rep, open(f"{O}/report.json", "w"), indent=1)
elif sys.argv[1] == "report":
    rep = json.load(open(f"{O}/report.json"))
    W = lambda p: {r["take_id"]: r["wer_cap1"] for r in jl(p)}
    base = {"real_blurC4": W(f"{A}/conf/g4/real_a/judge.jsonl"), "real_blur045": W(f"{A}/conf/g4/real_a/judge.jsonl")}
    base.update({f"c4_s{s}_sharp": W(f"{C4[s]}/g5/a/judge.jsonl") for s in C4})
    L = ["| condition | sharpness ratio before -> after | readability before | after | paired diff | n |", "|---|---|---|---|---|---|"]
    for cond, b in base.items():
        a = W(f"{O}/{cond}/a/judge.jsonl"); k = sorted(set(a) & set(b))
        before = rep["c4_ratio"][cond.split("_")[1][1:]] if cond.startswith("c4") else 1.0
        L.append(f"| {cond} | {before:.2f} -> {rep[cond]['ratio']:.2f} | {mean(b[x] for x in k):.3f} | {mean(a[x] for x in k):.3f} | "
                 f"{mean(a[x] - b[x] for x in k):+.3f} | {len(k)} |")
    open(f"{O}/summary.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))

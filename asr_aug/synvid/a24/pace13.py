"""A24 7.13 P1: onset / pace audit, real vs zero-shot vs C4, on conf40 and heldout30. CPU, usr2 env (torch, av).
Per clip, from the ApNet mouth-opening series of the judge crop (g4.py, same smoothing and activity threshold thr_speed):
  lead / active / tail (s)   first and last frame whose opening velocity > thr, as a21/pace.py
  speed_all                  95th pct of velocity over the whole clip (= g4 likeness speed)
  speed_act                  95th pct of velocity inside the active span only
  spw                        active span / words
  a_on, a_off (s)            first / last 20 ms audio frame within 30 dB of the clip's own peak (real: source clip audio,
                             generated: LTX's own soundtrack), and mouth lag = lead - a_on
Output a24/pace13/pace13.json + summary.md (medians per run; paired C4 - real and zs - real per sentence).
usage: pace13.py"""
import json, os, sys
from statistics import median
import importlib.util
import av, numpy as np, torch
os.environ.setdefault("T2M2_G4", "/scratch/pa2753/synvid/a21/ltx/g5")

SV = "/scratch/pa2753/synvid"; O = f"{SV}/a24/pace13"; os.makedirs(O, exist_ok=True)
sp_ = importlib.util.spec_from_file_location("g4mod", f"{SV}/t2m2/code/g4.py"); g4 = importlib.util.module_from_spec(sp_); sp_.loader.exec_module(g4)
st = torch.load(f"{SV}/t2m2/g4/apnet.pth", map_location="cpu"); M = g4.ApNet(); M.load_state_dict(st["m"]); M.eval()
MU, SD = st["mu"], st["sd"]; THR = json.load(open(f"{SV}/a21/ltx/g5/g4_report.json"))["thr_speed"]
jl = g4.jl
pool = {r["id"]: r for r in jl(f"{SV}/t2m2/pool/pool.jsonl")}
A = f"{SV}/a24"
SETS = {
    "conf40": dict(real=f"{A}/conf/g4/real_a/rows.jsonl",
                   runs={"zs_s1": f"{A}/conf/zs_s1_a100", "zs_s3": f"{A}/conf/zs_s3", "zs_s5": f"{A}/conf/zs_s5_a100",
                         "c4_s1": f"{A}/conf/c4_s1", "c4_s3": f"{A}/conf/c4_s3", "c4_s5": f"{A}/conf/c4_s5"}),
    "heldout30": dict(real=f"{SV}/t2m2/g4/real_a/rows.jsonl",
                      runs={"zs_s1": f"{SV}/a21/ltx", "zs_s3": f"{A}/s4/seed3", "zs_s5": f"{A}/s4/seed5",
                            "c4_s1": f"{A}/c/c4_s1", "c4_s3": f"{A}/c/c4_s3", "c4_s5": f"{A}/c/c4_s5"}),
}


def audio_on_off(path):
    try:
        with av.open(path) as c:
            if not c.streams.audio:
                return None, None
            rs = av.AudioResampler(format="s16", layout="mono", rate=16000)
            x = np.concatenate([f.to_ndarray().reshape(-1) for fr in c.decode(audio=0) for f in rs.resample(fr)]).astype(np.float32)
    except Exception:
        return None, None
    n = 320; k = len(x) // n
    if k < 2:
        return None, None
    db = 10 * np.log10((x[:k * n].reshape(k, n) ** 2).mean(1) + 1e-6)
    on = np.nonzero(db > db.max() - 30)[0]
    return float(on[0] * 0.02), float((on[-1] + 1) * 0.02)


def measure(npz, words, audio):
    fr = g4.u8(npz); ap = g4.aperture_series(M, MU, SD, fr, "cpu")
    ap = np.convolve(ap, np.ones(3) / 3, mode="same"); v = np.abs(np.diff(ap)) * 25
    act = np.nonzero(v > THR)[0]; n = len(fr)
    d = dict(frames=n, total=n / 25, speed_all=float(np.percentile(v, 95)))
    if len(act):
        a0, a1 = int(act[0]), int(act[-1])
        d.update(lead=a0 / 25, active=(a1 - a0 + 1) / 25, tail=(n - 1 - a1) / 25, spw=(a1 - a0 + 1) / 25 / max(words, 1),
                 speed_act=float(np.percentile(v[a0:a1 + 1], 95)))
    on, off = audio_on_off(audio)
    d.update(a_on=on, a_off=off, lag=(d["lead"] - on) if on is not None and "lead" in d else None)
    return d


out, L = {}, []
K = ["total", "lead", "active", "tail", "spw", "speed_all", "speed_act", "a_on", "lag"]
for S, cfg in SETS.items():
    res = {}
    real = {}
    for r in jl(cfg["real"]):
        rid = os.path.basename(r["npz_path"])[:-4]
        real[r["sid"]] = measure(r["npz_path"], r["words"], pool[rid]["video"])
    res["real"] = real
    for name, G in cfg["runs"].items():
        ok = {}
        for c in sorted(jl(f"{G}/check.jsonl"), key=lambda c: c["seed"]):
            if c["ok"]:
                ok.setdefault(c["sid"], c["path"])
        res[name] = {r["sid"]: measure(r["npz_path"], r["words"], ok.get(r["sid"], ""))
                     for r in jl(f"{G}/g5/a/rows.jsonl") if r.get("valid", True) and os.path.exists(r["npz_path"])}
        print(S, name, len(res[name]), flush=True)
    out[S] = res
    med = lambda run, k: median([x[k] for x in res[run].values() if x.get(k) is not None]) if any(x.get(k) is not None for x in res[run].values()) else float("nan")
    L += [f"\n### {S} (medians; thr_speed {THR:.3f})", "| run | n | " + " | ".join(K) + " |", "|---" * (len(K) + 2) + "|"]
    for run in res:
        L.append(f"| {run} | {len(res[run])} | " + " | ".join(f"{med(run, k):.3f}" for k in K) + " |")
    L.append("\nPaired vs real (median over sentences of run - real):")
    L += ["| run | " + " | ".join(K) + " |", "|---" * (len(K) + 1) + "|"]
    for run in [r for r in res if r != "real"]:
        cells = []
        for k in K:
            dd = [res[run][s][k] - real[s][k] for s in res[run] if s in real and res[run][s].get(k) is not None and real[s].get(k) is not None]
            cells.append(f"{median(dd):+.3f}" if dd else "")
        L.append(f"| {run} | " + " | ".join(cells) + " |")
json.dump(out, open(f"{O}/pace13.json", "w"), indent=1)
open(f"{O}/summary.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))

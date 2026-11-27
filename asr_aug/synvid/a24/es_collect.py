"""A24 7.16 end-silence gate: C4 vs endsil 0.6 / 1.0 (seeds 1/3/5) on heldout30. CPU, usr2 env (torch).
Per run: readability (g5/verdict.json), sharp, ApNet speed / spw (verdict likeness) and, per clip from the judge crops
(g5/a/rows.jsonl, same ApNet threshold as pace13.py): total, lead, active, tail (s), speed_act. Medians over clips.
Rule (PLAN 7.16, goal 1 = accurate video): pass if 3-seed median tail >= 0.5 s AND 3-seed mean spw <= 0.49 AND 3-seed
mean readability - C4 <= 0.147. -> a24/v/endsil_summary.md (stdout too)
usage: es_collect.py"""
import json, os
import importlib.util
from statistics import mean, median
import numpy as np, torch
os.environ.setdefault("T2M2_G4", "/scratch/pa2753/synvid/a21/ltx/g5")

SV = "/scratch/pa2753/synvid"; A = f"{SV}/a24"
sp_ = importlib.util.spec_from_file_location("g4mod", f"{SV}/t2m2/code/g4.py"); g4 = importlib.util.module_from_spec(sp_); sp_.loader.exec_module(g4)
st = torch.load(f"{SV}/t2m2/g4/apnet.pth", map_location="cpu"); M = g4.ApNet(); M.load_state_dict(st["m"]); M.eval()
MU, SD = st["mu"], st["sd"]; THR = json.load(open(f"{SV}/a21/ltx/g5/g4_report.json"))["thr_speed"]
jl = g4.jl


def clip(npz):
    fr = g4.u8(npz); ap = np.convolve(g4.aperture_series(M, MU, SD, fr, "cpu"), np.ones(3) / 3, mode="same")
    v = np.abs(np.diff(ap)) * 25; act = np.nonzero(v > THR)[0]; n = len(fr); d = dict(total=n / 25)
    if len(act):
        a0, a1 = int(act[0]), int(act[-1])
        d.update(lead=a0 / 25, active=(a1 - a0 + 1) / 25, tail=(n - 1 - a1) / 25, speed_act=float(np.percentile(v[a0:a1 + 1], 95)))
    return d


def run(d):
    vf = f"{d}/g5/verdict.json"
    if not os.path.exists(vf):
        return None
    v = json.load(open(vf)); cs = [clip(r["npz_path"]) for r in jl(f"{d}/g5/a/rows.jsonl") if r.get("valid", True) and os.path.exists(r["npz_path"])]
    md = lambda k: median([c[k] for c in cs if k in c])
    return dict(read=v["readability"], sharp=v["sharp"], speed=v["likeness"]["speed"], spw=v["likeness"]["spw"],
                **{k: md(k) for k in ("total", "lead", "active", "tail", "speed_act")})


RUNS = {"C4": f"{A}/c/c4_s{{s}}", "endsil 0.6": f"{A}/v/es06_s{{s}}", "endsil 1.0": f"{A}/v/es10_s{{s}}"}
res = {n: {s: run(p.format(s=s)) for s in (1, 3, 5)} for n, p in RUNS.items()}
K = ["read", "sharp", "speed", "spw", "total", "lead", "active", "tail", "speed_act"]
L = ["Real heldout30: readability 0.231, speed 2.41, spw 0.398, total 3.34, lead 0.08, active 2.46, tail 0.76, speed_act 2.51 (pace13).", "",
     "| run | " + " | ".join(K) + " | read vs C4 | verdict |", "|---" * (len(K) + 3) + "|"]
c4 = res["C4"]
for n, r in res.items():
    if not all(r.values()):
        L.append(f"| {n} | pending " + "| " * (len(K) + 1) + "|"); continue
    m = {k: mean(x[k] for x in r.values()) for k in K}; m["tail"] = median(x["tail"] for x in r.values())
    dr = mean(r[s]["read"] - c4[s]["read"] for s in (1, 3, 5))
    verdict = "reference" if n == "C4" else ("PASS" if m["tail"] >= 0.5 and m["spw"] <= 0.49 and dr <= 0.147 else "fail")
    L.append(f"| {n} | " + " | ".join(f"{m[k]:.3f}" for k in K) + f" | {dr:+.3f} | {verdict} |")
out = "\n".join(L) + "\n"; print(out); open(f"{A}/v/endsil_summary.md", "w").write(out)

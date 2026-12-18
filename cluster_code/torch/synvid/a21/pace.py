import sys, json, os
sys.path.insert(0, "/scratch/pa2753/synvid/t2m2")
os.environ.setdefault("T2M2_G4", "/scratch/pa2753/synvid/a21/ltx/g5")
import numpy as np, torch
import importlib.util
_sp=importlib.util.spec_from_file_location('g4mod','/scratch/pa2753/synvid/t2m2/code/g4.py'); g4=importlib.util.module_from_spec(_sp); _sp.loader.exec_module(g4)
G = "/scratch/pa2753/synvid/a21/ltx/g5"
rep = json.load(open(f"{G}/g4_report.json")); thr = rep["thr_speed"]
st = torch.load(f"{G}/apnet.pth", map_location="cpu"); m = g4.ApNet(); m.load_state_dict(st["m"]); m.eval()
mu, sd = st["mu"], st["sd"]
out = {}
for s in ["a", "real_a"]:
    rows = g4.jl(f"{G}/{s}/rows.jsonl"); res = []
    for r in rows:
        fr = g4.u8(r["npz_path"])
        ap = g4.aperture_series(m, mu, sd, fr, "cpu")
        ap = np.convolve(ap, np.ones(3) / 3, mode="same"); sp = np.abs(np.diff(ap)) * 25
        act = np.nonzero(sp > thr)[0]; n = len(fr)
        if len(act) == 0: res.append(dict(sid=r["sid"], words=r["words"], frames=n, active=None)); continue
        a0, a1 = int(act[0]), int(act[-1])
        res.append(dict(sid=r["sid"], words=r["words"], frames=n, total=n/25, lead=a0/25, active=(a1-a0+1)/25, tail=(n-1-a1)/25, spw=(a1-a0+1)/25/r["words"], tpw=n/25/r["words"]))
    out[s] = res
json.dump(out, open("/scratch/pa2753/synvid/a21/pace.json", "w"), indent=1)
def med(k, s): return float(np.median([x[k] for x in out[s] if x.get("active") is not None]))
for s in out:
    print(s, {k: round(med(k, s), 3) for k in ["total", "lead", "active", "tail", "spw", "tpw"]})
r0, l0 = out["real_a"][0], out["a"][0]
print("a_00 real", {k: round(v, 2) if isinstance(v, float) else v for k, v in r0.items()}); print("a_00 ltx", {k: round(v, 2) if isinstance(v, float) else v for k, v in l0.items()})
# per-clip ratio ltx/real of total and active
import statistics
rt = [a["total"]/b["total"] for a, b in zip(out["a"], out["real_a"]) if a.get("active") and b.get("active")]
ra = [a["active"]/b["active"] for a, b in zip(out["a"], out["real_a"]) if a.get("active") and b.get("active")]
print("ratio ltx/real total median", round(statistics.median(rt), 2), "active median", round(statistics.median(ra), 2), "n", len(rt))

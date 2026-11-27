"""A24 7.13: V1-V5 (C4 variants) vs C4 on heldout30, seeds 1/3/5. Reads each run's g5/verdict.json.
Rule (7.13): better than C4 if 3-seed mean ApNet speed or sharpness rises by >= 10 % (both are below real) and the
3-seed mean readability is not worse than C4's by > 0.147. -> a24/v/summary.md (stdout too)"""
import json, os
from statistics import mean

A = "/scratch/pa2753/synvid/a24"
V = lambda d: json.load(open(f"{d}/g5/verdict.json")) if os.path.exists(f"{d}/g5/verdict.json") else None
RUNS = {"C4": f"{A}/c/c4_s{{s}}", "V1 iPhone frames": f"{A}/v/v1_s{{s}}", "V2 LoRA 1.25": f"{A}/v/v2_s{{s}}",
        "V3 LoRA step 3000": f"{A}/v/v3k3_s{{s}}", "V3 LoRA step 4000": f"{A}/v/v3k4_s{{s}}",
        "V4 CFG 4.0": f"{A}/v/v4_s{{s}}", "V5 auto-duration": f"{A}/v/v5_s{{s}}",
        "V6 iPhone v34 frames, MacBook-sized face (7.20)": f"{A}/v/v6_s{{s}}", "V7 articulation prompt (7.20)": f"{A}/v/v7_s{{s}}"}
real = V(f"{A}/c/c4_s1")["real_readability"]
L = [f"Real heldout30 readability {real:.3f}; real ApNet speed 2.41, spw 0.398; sharpness is gen/real (real = 1).", "",
     "| run | readability s1 / s3 / s5 | mean | vs C4 (paired) | sharp | speed | spw | n | verdict |", "|---|---|---|---|---|---|---|---|---|"]
c4 = {s: V(RUNS["C4"].format(s=s)) for s in (1, 3, 5)}
m = lambda vs, f: mean(f(v) for v in vs)
for name, pat in RUNS.items():
    v = {s: V(pat.format(s=s)) for s in (1, 3, 5)}
    if not all(v.values()):
        L.append(f"| {name} | " + " / ".join(f"{x['readability']:.3f}" if x else "-" for x in v.values()) + " | pending | | | | | | |"); continue
    vs = list(v.values()); cs = list(c4.values())
    r, sh, sp, spw = m(vs, lambda x: x["readability"]), m(vs, lambda x: x["sharp"]), m(vs, lambda x: x["likeness"]["speed"]), m(vs, lambda x: x["likeness"]["spw"])
    d = [v[s]["readability"] - c4[s]["readability"] for s in (1, 3, 5)]
    if name == "C4":
        verdict = "reference"
    else:
        up = sp >= 1.1 * m(cs, lambda x: x["likeness"]["speed"]) or sh >= 1.1 * m(cs, lambda x: x["sharp"])
        verdict = "better" if up and mean(d) <= 0.147 else ("worse readability" if mean(d) > 0.147 else "no gain")
        if mean(d) < -0.147: verdict += "; readability lead (7.20)"
    L.append(f"| {name} | " + " / ".join(f"{x['readability']:.3f}" for x in vs) + f" | {r:.3f} | " + " ".join(f"{x:+.3f}" for x in d)
             + f" (mean {mean(d):+.3f}) | {sh:.2f} | {sp:.2f} | {spw:.3f} | {'/'.join(str(x['judged']) for x in vs)} | {verdict} |")
out = "\n".join(L) + "\n"; print(out); os.makedirs(f"{A}/v", exist_ok=True); open(f"{A}/v/summary.md", "w").write(out)

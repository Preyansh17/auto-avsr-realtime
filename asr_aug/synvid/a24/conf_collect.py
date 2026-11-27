"""A24 7.12: conf40 summary. Zero-shot vs C4 at seeds 1/3/5: readability per seed, paired difference, 3-seed means,
pass rule (C4 lower by > 0.147), real reference, ApNet range/speed, sentence-level paired view (clips judged in both).
usage: conf_collect.py   -> a24/conf/summary.md (stdout too)"""
import json, os
from statistics import mean

A = "/scratch/pa2753/synvid/a24/conf"
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []
# each run was submitted twice (l40s_public and a100_tandon `_a100` twin, 7.12); the copy that ran is used
R = lambda d: next((x for x in (d, d + "_a100") if os.path.exists(f"{A}/{x}/g5/verdict.json")), d)
V = lambda d: json.load(open(f"{A}/{R(d)}/g5/verdict.json")) if os.path.exists(f"{A}/{R(d)}/g5/verdict.json") else None
J = lambda d: {r["take_id"]: r["wer_cap1"] for r in jl(f"{A}/{R(d)}/g5/a/judge.jsonl")}
real = {r["take_id"]: r["wer_cap1"] for r in jl(f"{A}/g4/real_a/judge.jsonl")}
L = ["| seed | zero-shot | C4 | C4 - zero-shot | n judged (zs / C4) | range zs / C4 | speed zs / C4 |", "|---|---|---|---|---|---|---|"]
zs, c4, d = [], [], []
for s in (1, 3, 5):
    a, b = V(f"zs_s{s}"), V(f"c4_s{s}")
    if not a or not b:
        L.append(f"| {s} | {a and a['readability']} | {b and b['readability']} | pending | | | |"); continue
    zs.append(a["readability"]); c4.append(b["readability"]); d.append(b["readability"] - a["readability"])
    L.append(f"| {s} | {a['readability']:.3f} | {b['readability']:.3f} | {d[-1]:+.3f} | {a['judged']} / {b['judged']} | "
             f"{a['likeness']['range']:.3f} / {b['likeness']['range']:.3f} | {a['likeness']['speed']:.2f} / {b['likeness']['speed']:.2f} |")
out = "\n".join(L) + "\n"
if real:
    out += f"\nReal reference (40 MacBook clips): readability {mean(real.values()):.3f}\n"
if len(d) == 3:
    out += (f"\n3-seed means: zero-shot {mean(zs):.3f}, C4 {mean(c4):.3f}, difference {mean(d):+.3f}; "
            f"rule (C4 lower by > 0.147): {'PASS' if mean(d) < -0.147 else 'FAIL'}\n")
    # sentence level: mean over seeds per sentence, only sentences judged in all six runs
    js = {f"{c}{s}": J(f"{c}_s{s}") for c in ("zs", "c4") for s in (1, 3, 5)}
    common = sorted(set.intersection(*[set(x) for x in js.values()]))
    if common:
        sd = [mean(js[f"c4{s}"][k] for s in (1, 3, 5)) - mean(js[f"zs{s}"][k] for s in (1, 3, 5)) for k in common]
        out += (f"Sentence level ({len(common)} sentences judged in all 6 runs): C4 better on {sum(x < 0 for x in sd)}, "
                f"worse on {sum(x > 0 for x in sd)}, tied {sum(x == 0 for x in sd)}; mean {mean(sd):+.3f}\n")
print(out)
open(f"{A}/summary.md", "w").write(out)

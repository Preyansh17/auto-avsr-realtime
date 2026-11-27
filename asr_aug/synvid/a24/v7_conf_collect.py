"""A24 7.20b: V7 (articulation prompt on C4) vs C4 on conf40, seeds 1/3/5. Rule 7.13: confirmed if 3-seed mean speed or
sharpness >= +10 % vs C4 and mean readability not worse than C4 by > 0.147. Output a24/conf/v7_summary.md (stdout too)."""
import json, os
from statistics import mean

A = "/scratch/pa2753/synvid/a24/conf"
R = lambda d: next((x for x in (d, d + "_a100", d + "_pre") if os.path.exists(f"{A}/{x}/g5/verdict.json")), None)
V = lambda d: json.load(open(f"{A}/{R(d)}/g5/verdict.json")) if R(d) else None
L = ["| seed | C4 | V7 | V7 - C4 | n (C4 / V7) | sharp C4 / V7 | speed C4 / V7 | s/word C4 / V7 |", "|---|---|---|---|---|---|---|---|"]
rows = []
for s in (1, 3, 5):
    c, v = V(f"c4_s{s}"), V(f"v7_s{s}")
    if not c or not v:
        L.append(f"| {s} | {c and c['readability']} | {v and v['readability']} | pending | | | | |"); continue
    rows.append((c, v))
    L.append(f"| {s} | {c['readability']:.3f} | {v['readability']:.3f} | {v['readability'] - c['readability']:+.3f} | "
             f"{c['judged']} / {v['judged']} | {c['sharp']:.2f} / {v['sharp']:.2f} | {c['likeness']['speed']:.2f} / "
             f"{v['likeness']['speed']:.2f} | {c['likeness']['spw']:.3f} / {v['likeness']['spw']:.3f} |")
out = "\n".join(L) + "\n"
if len(rows) == 3:
    m = lambda f, i: mean(f(r[i]) for r in rows)
    rc, rv = m(lambda x: x["readability"], 0), m(lambda x: x["readability"], 1)
    sc, sv = m(lambda x: x["sharp"], 0), m(lambda x: x["sharp"], 1)
    pc, pv = m(lambda x: x["likeness"]["speed"], 0), m(lambda x: x["likeness"]["speed"], 1)
    up = pv >= 1.1 * pc or sv >= 1.1 * sc; ok = rv - rc <= 0.147
    out += (f"\n3-seed means: readability C4 {rc:.3f} / V7 {rv:.3f} ({rv - rc:+.3f}); speed {pc:.2f} / {pv:.2f} "
            f"({100 * (pv / pc - 1):+.0f} %); sharp {sc:.2f} / {sv:.2f} ({100 * (sv / sc - 1):+.0f} %); real readability "
            f"{rows[0][0]['real_readability']:.3f}\nRule 7.13: {'CONFIRMED' if up and ok else 'NOT CONFIRMED'} "
            f"(speed/sharp +10 %: {up}; readability within 0.147: {ok})\n")
print(out)
open(f"{A}/v7_summary.md", "w").write(out)

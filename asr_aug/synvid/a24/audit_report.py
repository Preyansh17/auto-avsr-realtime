"""A24 S1/S2 report: audit.json -> summary.md (medians over the 30 heldout30 sentences). Any python3 with numpy."""
import json, sys
import numpy as np

P = sys.argv[1] if len(sys.argv) > 1 else "/scratch/pa2753/synvid/a24/audit"
R = json.load(open(f"{P}/audit.json")); S = R["sentences"]
med = lambda xs: float(np.median([x for x in xs if x is not None])) if any(x is not None for x in xs) else float("nan")
L = []


def row(name, getter, keys=("contrast", "bright", "sharp", "mouth_px", "scale", "psnr")):
    vals = [getter(s) for s in S.values()]
    vals = [v for v in vals if v]
    cells = [f"{med([v.get(k) for v in vals]):.2f}" if any(k in v for v in vals) else "" for k in keys]
    L.append(f"| {name} | {len(vals)} | " + " | ".join(cells) + " |")


hdr = "| stage | n | contrast (std) | brightness | sharpness (lap var) | mouth px (native) | devcrop scale | PSNR vs D |\n|---|---|---|---|---|---|---|---|"
L += ["# A24 S1 audit: video metrics per pipeline stage (median over heldout30 sentences)", "",
      "Mouth-ROI stages (A, B, C) are resized to 96x96 so values are comparable; D/E are the centre 88 of the devcrop crop.", "",
      "## Real reference clips (A -> D -> E)", "", hdr]
row("A raw source ROI", lambda s: s["real"]["A"]); row("D devcrop grey", lambda s: s["real"]["D"]); row("E judge mp4", lambda s: s["real"]["E"])
for dev in ("macbook", "iphone"):
    row(f"A raw ROI, {dev}", lambda s, d=dev: s["real"]["A"] if s["real"]["device"] == d else None)
    row(f"D devcrop, {dev}", lambda s, d=dev: s["real"]["D"] if s["real"]["device"] == d else None)
L += ["", "## LTX first-frame path (template clip A -> first frame B -> LTX frame 0)", "", hdr]
row("A template frame 0 ROI", lambda s: s["template"]["A0"]); row("A template whole clip", lambda s: s["template"]["A"])
row("D template devcrop", lambda s: s["template"]["D"]); row("B 768 first frame", lambda s: s["B"])
row("C ltx frame 0 (same ROI as B)", lambda s: {k[3:]: v for k, v in (s["gen"].get("ltx", {}).get("B_vs_C0") or {}).items() if k.startswith("c0_")} | (
    {"psnr": s["gen"]["ltx"]["B_vs_C0"]["psnr"]} if s["gen"].get("ltx", {}).get("B_vs_C0") else {}))
for g in R["gens"]:
    L += ["", f"## Generator `{g}` (C raw 768 -> D -> E)", "", hdr]
    row("C whole clip", lambda s, g=g: s["gen"].get(g, {}).get("C")); row("C first 10 %", lambda s, g=g: s["gen"].get(g, {}).get("C_first10"))
    row("C last half", lambda s, g=g: s["gen"].get(g, {}).get("C_last_half")); row("D devcrop", lambda s, g=g: s["gen"].get(g, {}).get("D"))
    row("E judge mp4", lambda s, g=g: s["gen"].get(g, {}).get("E"))
L += ["", "## LoRA training clips: source A vs 768 training clip B' (10 per source)", "",
      "| source | device | n | A contrast | B' contrast | A sharp | B' sharp | A mouth px | B' mouth px | resize |", "|---|---|---|---|---|---|---|---|---|---|"]
for src in sorted({r["src"] for r in R.get("lora_train", [])}):
    rs = [r for r in R["lora_train"] if r["src"] == src]
    g = lambda st, k: med([r[st].get(k) for r in rs])
    L.append(f"| {src} | {rs[0]['device']} | {len(rs)} | {g('A','contrast'):.1f} | {g('Bp','contrast'):.1f} | {g('A','sharp'):.0f} | {g('Bp','sharp'):.0f} | "
             f"{g('A','mouth_px'):.0f} | {g('Bp','mouth_px'):.0f} | {med([r['resize'] for r in rs]):.2f} |")
L += ["", "## S2: per-source (device) metrics over all pool crops", "",
      "| source | device | n | frame sizes | mouth px (native) | devcrop scale | D contrast | D brightness | D sharp |", "|---|---|---|---|---|---|---|---|---|"]
for src, d in R.get("s2", {}).items():
    if src.startswith("real_heldout"):
        continue
    L.append(f"| {src} | {d['device']} | {d['n']} | {', '.join(d['sizes'])} | {d['mouth_px']:.0f} | {d['scale']:.2f} | {d['contrast']:.1f} | {d['bright']:.0f} | {d['sharp']:.0f} |")
L += ["", "| real heldout30 by device | n | readability (mean capped WER) | pooled WER |", "|---|---|---|---|"]
for dev in ("macbook", "iphone"):
    if f"real_heldout_{dev}" not in R.get("s2", {}):
        continue
    d = R["s2"][f"real_heldout_{dev}"]; L.append(f"| {dev} | {d['n']} | {d['readability']:.3f} | {d['pooled']:.3f} |")
open(f"{P}/summary.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))

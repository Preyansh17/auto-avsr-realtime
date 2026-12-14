"""PLAN 8.3.1 LV pool items (any python3, seconds). For fold f in (1, 2), chunk k in 0..11: C2's items (a27/x/items_F<f>_c<k>: same
1,200 sids, sentences, in-home first frames and round-robin assignment) with only the prompt replaced by the C4 template of the same
sid (a22/x/items_0_c<k>). DurationHead length is set by the launcher (A21_AUTO_DUR), not here. Also seeds the gen dirs with the 240
8.2 arm-C V5-home clips (identical items / settings / seeds): raw <sid>_s1.mp4 and _s2.mp4 copied, the gate skips existing clips.
Out: a32/pool/x/items_F<f>_c<k>/{items.jsonl, prep.json}, a32/pool/x/gen_F<f>_c<k>/raw/, a32/pool/items_report.json."""
import json, shutil
from pathlib import Path

SV = Path("/scratch/pa2753/synvid"); OUT = SV / "a32/pool/x"; GEN = SV / "a32/gen"
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
V7 = "speaking clearly with large, clearly visible mouth movements, articulating every word"
C4 = "speaking clearly at a calm, natural pace"
rep = dict(items=0, copied_s1=0, copied_s2=0)
for f in (1, 2):
    for k in range(12):
        c = f"c{k:02d}"; src = SV / f"a27/x/items_F{f}_{c}"; base = {r["sid"]: r for r in jl(SV / f"a22/x/items_0_{c}/items.jsonl")}
        out = []
        for r in jl(src / "items.jsonl"):
            b = base[r["sid"]]
            assert b["text"] == r["text"] and V7 in r["prompt"] and r["prompt"].replace(V7, C4) == b["prompt"], (f, c, r["sid"])
            out.append({**r, "prompt": b["prompt"]})
        assert len(out) == 100
        d = OUT / f"items_F{f}_{c}"; d.mkdir(parents=True, exist_ok=True)
        (d / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out)); shutil.copy(src / "prep.json", d / "prep.json")
        (OUT / f"gen_F{f}_{c}/raw").mkdir(parents=True, exist_ok=True); rep["items"] += len(out)
# seed with the 8.2 arm-C clips: same item (fold, chunk, sid, first frame, prompt), same settings and seeds
pool_items = {(f, k): {r["sid"]: r for r in jl(OUT / f"items_F{f}_c{k:02d}/items.jsonl")} for f in (1, 2) for k in range(12)}
for j in range(4):
    for r in jl(GEN / f"items_home_c{j}/items.jsonl"):
        f = r["fold"]; k = int(r["src_gen"][-2:]); p = pool_items[(f, k)][r["src_sid"]]
        assert p["prompt"] == r["prompt"] and p["first_frame"] == r["first_frame"] and p["text"] == r["text"], r["sid"]
        for s in (1, 2):
            a = GEN / f"v5h_c{j}/raw/{r['sid']}_s{s}.mp4"
            if a.exists():
                shutil.copy(a, OUT / f"gen_F{f}_c{k:02d}/raw/{r['src_sid']}_s{s}.mp4"); rep[f"copied_s{s}"] += 1
(SV / "a32/pool/items_report.json").write_text(json.dumps(rep, indent=1)); print(json.dumps(rep))

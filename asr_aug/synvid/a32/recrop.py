"""PLAN 8.1b.9: devcrop manifest for every original-seed attempt that has no crop of its own (failed the Whisper check; its row,
if any, holds the retry seed's crop). Same devcrop command / recipe / reference as a24/code/gate.sbatch (run by a32.sbatch recrop).
Groups: B70 tier A synthetic runs, tier B (v5 / es06 / es10 / k3), pools x1200_v7, C2, C2X (original = seed 1).
Out: a32/recrop/devcrop_manifest.jsonl {id, video}, a32/recrop/map.jsonl {id, group, run, sid, seed, video}, npz -> a32/recrop/npz."""
import glob, json, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import SV, A32, jl, b70_runs  # noqa: E402

O = A32 / "recrop"; (O / "npz").mkdir(parents=True, exist_ok=True)
rows = []
if len(sys.argv) > 1 and sys.argv[1] == "lora":  # priority 5: the S8b / S8c LoRA training clips (768 renders) -> devcrop
    from pathlib import Path
    for g, f in (("lora_s8b", SV / "a24/s8/dataset_iphone.jsonl"), ("lora_s8c", SV / "a26/s8c/dataset_s8c.jsonl")):
        for r in jl(f):
            if os.path.exists(r["video"]): rows.append(dict(id=f"{g}__{Path(r['video']).stem}", group=g, src_id=Path(r["video"]).stem, video=r["video"]))
    done = {os.path.basename(x)[:-4] for x in glob.glob(str(O / "npz/*.npz"))}
    (O / "lora_manifest.jsonl").write_text("".join(json.dumps(dict(id=r["id"], video=r["video"])) + "\n" for r in rows if r["id"] not in done))
    (O / "lora_map.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows)); print("lora clips", len(rows)); sys.exit(0)


def failed(rundir, seed0, group, run):
    for c in jl(f"{rundir}/check.jsonl"):
        if int(c["seed"]) == seed0 and not c["ok"] and c.get("path") and os.path.exists(c["path"]):
            rows.append(dict(id=f"{group}__{run}__{c['sid']}_s{seed0}", group=group, run=run, sid=c["sid"], seed=seed0, video=c["path"]))


for r in b70_runs():
    if r["rundir"]: failed(r["rundir"], r["seed"], "b70_" + r["recipe"], r["name"])
for d in sorted(glob.glob(str(SV / "a24/v/*")) + glob.glob(str(SV / "a24/k/*"))):
    nm = os.path.basename(d)
    if re.match(r"^(v5|es06|es10)_s\d+$|^k3", nm):
        m = re.search(r"_s(\d+)$", nm); failed(d, int(m.group(1)) if m else 1, "tb_" + nm.split("_")[0], nm)
for g, pat in {"x1200_v7": "a22/x/gen_v7_c*", "C2": "a27/x/gen_F*_c*", "C2X": "a31/c2x/x/gen_F*_c*"}.items():
    for d in sorted(glob.glob(str(SV / pat))): failed(d, 1, g, os.path.basename(d))
for d in sorted(glob.glob(str(A32 / "gen/*"))):  # PLAN 8.2 V5 test: v5c / k3c _s<seed> (conf40), v5h / c4h _c<k> (seed 1)
    nm = os.path.basename(d); m = re.match(r"^(v5c|k3c)_s(\d+)$|^(v5h|c4h)_c\d$", nm)
    if m and os.path.exists(f"{d}/check.jsonl"): failed(d, int(m.group(2)) if m.group(2) else 1, "v5t", nm)
for d in sorted(glob.glob(str(A32 / "pool/x/gen_F*_c*"))):  # PLAN 8.3 LV pool (seed-1 originals)
    if os.path.exists(f"{d}/check.jsonl"): failed(d, 1, "v5p", os.path.basename(d))
for d in sorted(glob.glob(str(A32 / "d/gen/*_s[0-9]"))):  # PLAN 8.4 phase D cells <arm>_s<seed> (c4d v5d s8d s8dv s8de)
    nm = os.path.basename(d)
    if os.path.exists(f"{d}/check.jsonl"): failed(d, int(nm.rsplit("_s", 1)[1]), "dph", nm)
# "only:<group>" (2026-12-14): one group, own manifest / map, so concurrent re-crops (8.3 pool, 8.4 phase D) never share a file
ONLY = sys.argv[1][5:] if len(sys.argv) > 1 and sys.argv[1].startswith("only:") else None
if ONLY: rows = [r for r in rows if r["group"] == ONLY]
MANF, MAPF = (f"devcrop_{ONLY}.jsonl", f"map_{ONLY}.jsonl") if ONLY else ("devcrop_manifest.jsonl", "map.jsonl")
done = {os.path.basename(f)[:-4] for f in glob.glob(str(O / "npz/*.npz"))}
(O / MANF).write_text("".join(json.dumps(dict(id=r["id"], video=r["video"])) + "\n" for r in rows if r["id"] not in done))
(O / MAPF).write_text("".join(json.dumps(r) + "\n" for r in rows))
from collections import Counter
print("failed originals to crop:", len(rows), "already done:", len(done & {r["id"] for r in rows}), dict(Counter(r["group"] for r in rows)))

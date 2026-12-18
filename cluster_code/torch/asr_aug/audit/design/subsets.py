import csv, sys, os, glob, re, collections, statistics as st
sys.path.insert(0, "/scratch/pa2753/asr_aug/code"); sys.path.insert(0, "/home/pa2753/auto-avsr-realtime")
from report import load
B = "/scratch/pa2753/asr_aug/runs"
model = sys.argv[1] if len(sys.argv) > 1 else "whisper"
def subset_of(path, ref, split):
    leg = "legacy" in path
    if split == "val":
        if leg: return "val_legacy_seen"
        return "val_but" if "but" in ref else "val_legal_other"
    if leg: return "test_legacy"
    return "test_legal"
res = collections.defaultdict(lambda: collections.defaultdict(list))
butacc = collections.defaultdict(list)
for d in sorted(glob.glob(f"{B}/{model}_*_seed[123]")):
    arm = re.match(rf"{model}_(.+)_seed\d$", os.path.basename(d)).group(1)
    for split in ("val", "test"):
        f = f"{d}/{split}_hyps.tsv"
        if not os.path.exists(f): continue
        rows = load(f)
        paths = {os.path.basename(r["path"]): r["path"] for r in csv.DictReader(open(f), delimiter="\t")}
        agg = collections.defaultdict(lambda: [0, 0])
        for u, r in rows.items():
            k = subset_of(paths[u], r["ref"], split)
            agg[k][0] += r["err"]; agg[k][1] += r["n"]
            agg[split + "_all"][0] += r["err"]; agg[split + "_all"][1] += r["n"]
            if k == "val_but":
                butacc[arm].append("but" in r["hyp"])
        for k, (e, n) in agg.items():
            res[arm][k].append(100 * e / n)
keys = ["val_all", "val_legacy_seen", "val_but", "val_legal_other", "test_all", "test_legal", "test_legacy"]
print("arm   " + " ".join(f"{k:>16s}" for k in keys) + "  but-hit")
for arm in sorted(res, key=lambda a: (a != "R", a)):
    cells = []
    for k in keys:
        v = res[arm].get(k)
        cells.append(f"{st.mean(v):6.2f}({len(v)})" if v else "      -")
    bh = butacc[arm]
    print(f"{arm:5s} " + " ".join(f"{c:>16s}" for c in cells) + (f"  {sum(bh)}/{len(bh)}" if bh else ""))

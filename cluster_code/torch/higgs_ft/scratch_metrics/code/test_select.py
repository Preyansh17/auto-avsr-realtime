"""Scratch test driver (not shipped): stand-in generation + stub scorer + stand-in PathBench scores."""
import csv, glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ft_metrics as M
import select_epoch as se

GENR = os.environ["HIGGS_FT_GEN"]
run = "A_t"
meta = se.load_meta(run)
splits = M.load_splits()
targets = M.split_targets(splits, "tts_val")
# stand-in: epoch -> an existing zero-shot run whose metadata/audio we reuse
standin = {0: "R1_stitch5_s1", 1: "R1_stitch5_s1", 2: "R1b_stitch10_s1", 3: "R2_median1_s1", 5: "R3_median5_s1",
           8: "LP_low5_s1", 12: "R1_stitch5_s2", 15: "R1_stitch5_s3"}
for e in meta["entries"]:
    src, _ = M.load_synth(standin[e["epoch"]], GENR)
    d = f"{GENR}/{e['run_name']}/synthetic/metadata"
    os.makedirs(d, exist_ok=True)
    rows = [src[n] for n in targets]
    with open(f"{d}/{e['run_name']}__c0.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
print("fake metadata written")


class A:
    pass


a = A()
a.run = run
a.allow_incomplete = False
a.force = False
a.dry_run = True
se.stage_prep(a, meta)

# stub scorer: returns the REAL embedding of that clip from the baseline v2 shards (so voice numbers are realistic)
store = M.EmbStore([f"{M.OUT_V2}/gen_{b}" for b in ["R1_stitch5_s1", "R1_stitch5_s2", "R1_stitch5_s3", "R1b_stitch10_s1",
                                                    "LP_low5_s1", "R2_median1_s1", "R3_median5_s1"]])


class Stub:
    def embed(self, wav):
        return wav


se.make_scorer = lambda: (Stub(), lambda p: {m: store.get("synthetic", p, m) for m in M.SV_MODELS})
se.stage_voice(a, meta)
se.stage_pb(a, meta)   # dry-run: prints the command

# stand-in PathBench scores: join pb_items.csv to existing scored csvs by audio_path
ex = {}
for f in glob.glob("/scratch/pa2753/pb_eval/out/*/items_scored.csv"):
    for r in csv.DictReader(open(f)):
        ex.setdefault(r["audio_path"], r)
items = list(csv.DictReader(open(f"{se.sdir(run)}/pb_items.csv")))
out = []
miss = 0
for it in items:
    r = ex.get(it["audio_path"])
    if r is None:
        miss += 1
        r = {}
    row = dict(it)
    row.update({m: r.get(m, "") for m in M.PB_METRICS})
    out.append(row)
os.makedirs(f"{se.sdir(run)}/pb_out", exist_ok=True)
M.write_csv(f"{se.sdir(run)}/pb_out/items_scored.csv", out, M.ITEM_FIELDS + list(M.PB_METRICS))
print(f"stand-in PathBench scores: {len(out)} items, {miss} without an existing score")

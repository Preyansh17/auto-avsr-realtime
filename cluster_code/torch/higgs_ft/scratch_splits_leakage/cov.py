import csv, glob, json, os
H=json.load(open("/scratch/pa2753/higgs_ft/scratch_splits_leakage/heldout_pids.json"))
for run in sorted(glob.glob("/scratch/pa2753/gen_runs/*/")):
    name=os.path.basename(run.rstrip("/"))
    metas=glob.glob(run+"synthetic/metadata/*.csv")
    if not metas: continue
    rows=[r for m in metas for r in csv.DictReader(open(m))]
    pids={r["prompt_id"] for r in rows}
    ok_audio={r["prompt_id"] for r in rows if os.path.exists(r["audio_path"])}
    refs=[r for r in csv.DictReader(open(run+"manifests/references.csv"))] if os.path.exists(run+"manifests/references.csv") else []
    print("%-24s rows=%4d uniq=%4d  test %2d/40  val %2d/20  audio_ok test %2d val %2d  dupe_rows=%d"%(name,len(rows),len(pids),len(set(H["test"])&pids),len(set(H["val"])&pids),len(set(H["test"])&ok_audio),len(set(H["val"])&ok_audio),len(rows)-len(pids)))

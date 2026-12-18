"""After exp1-GT generation: build everything the existing eval chains need, per condition.
  - /scratch/pa2753/tts_eval/pairs_gen_EXP1GT_<cond>.json   (transcript/norm/real_path/syn_path/real_dur/syn_dur)
  - <run>/manifests/real_manifest.csv, references.csv       (v2 chain inputs)
  - /scratch/pa2753/pb_eval/exp1gt_items.csv                (PathBench items, real + synthetic)
  - prints per-condition duration ratios (synthetic / real, same sentence)
Only writes under /scratch/pa2753.
"""
import csv
import glob
import json
import re
import statistics

GEN = "/scratch/pa2753/gen_runs"
BINGGE_REAL_MANIFEST = "/scratch/th3482/TORGO/runs/patient_higgs_whisper_20260702_072656/manifests/real_manifest.csv"
CONDS = {"bingge_stitch5": "stitch5", "bingge_stitch10": "stitch10"}

refs = json.load(open(f"{GEN}/_refs/refs.json"))
gt = json.load(open("/scratch/pa2753/tts_eval/pairs_exp1_gt.json"))
real_rows = list(csv.DictReader(open(BINGGE_REAL_MANIFEST)))
if "speaker" in real_rows[0]:
    real_rows = [r for r in real_rows if r["speaker"] == "bingge"]

items, seen_real = [], set()
for cond, ref_key in CONDS.items():
    root = f"{GEN}/EXP1GT_{cond}"
    meta_files = glob.glob(f"{root}/synthetic/metadata/*.csv")
    meta = {}
    for mf in meta_files:
        for r in csv.DictReader(open(mf)):
            meta[r["prompt_id"]] = r

    pairs = []
    for g in (x for x in gt if x["condition"] == cond):
        m = meta.get(g["prompt_id"])
        if not m or not glob.glob(m["audio_path"]):
            print(f"  MISSING synthetic clip: {cond} {g['transcript']!r}")
            continue
        norm = re.sub(r"[^a-z' ]+", " ", g["transcript"].lower()).split()
        pairs.append({"transcript": g["transcript"], "norm": " ".join(norm), "real_path": g["real_path"],
                      "syn_path": m["audio_path"], "real_dur": g["real_dur"], "syn_dur": float(m["duration_sec"]),
                      "real_split": "train"})
    json.dump(pairs, open(f"/scratch/pa2753/tts_eval/pairs_gen_EXP1GT_{cond}.json", "w"), indent=1)

    with open(f"{root}/manifests/real_manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(real_rows[0].keys()))
        w.writeheader()
        w.writerows(real_rows)
    ref = refs[ref_key]
    with open(f"{root}/manifests/references.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["utt_id", "speaker", "severity", "split", "transcript", "audio_path",
                                          "duration_sec", "selection", "stitched_reference_count",
                                          "stitched_source_audio_paths"])
        w.writeheader()
        w.writerow({"utt_id": f"ref_{ref_key}", "speaker": "bingge", "severity": "n/a", "split": "train",
                    "transcript": ref["transcript"], "audio_path": ref["audio_path"],
                    "duration_sec": ref["duration_sec"], "selection": f"exp1gt_{ref_key}",
                    "stitched_reference_count": len(ref["source_audio_paths"]),
                    "stitched_source_audio_paths": "|".join(ref["source_audio_paths"])})

    for p in pairs:
        if p["real_path"] not in seen_real:
            seen_real.add(p["real_path"])
            items.append({"source": "real", "speaker": "bingge", "severity": "real_exp1gt_matched",
                          "audio_path": p["real_path"], "transcript": p["transcript"]})
        items.append({"source": "synthetic", "speaker": "bingge", "severity": f"exp1gt_{cond}",
                      "audio_path": p["syn_path"], "transcript": p["transcript"]})

    ratios = [p["syn_dur"] / p["real_dur"] for p in pairs]
    within = sum(0.8 <= r <= 1.2 for r in ratios)
    print(f"{cond}: {len(pairs)} pairs  duration ratio syn/real  median={statistics.median(ratios):.2f} "
          f"mean={statistics.mean(ratios):.2f} max={max(ratios):.2f}  within +-20%: {within}/{len(ratios)}")

with open("/scratch/pa2753/pb_eval/exp1gt_items.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["source", "speaker", "severity", "audio_path", "transcript"])
    w.writeheader()
    w.writerows(items)
print("wrote exp1gt_items.csv rows:", len(items))

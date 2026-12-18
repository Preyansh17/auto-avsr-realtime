import csv
import json

R = "/scratch/th3482/TORGO/runs"
RUNS = [
    ("baseline", "patient_higgs_whisper_paperstyle_20260702_080650"),
    ("stitch5", "patient_higgs_whisper_paperstyle_stitch5_20260709_074502"),
    ("stitch10", "patient_higgs_whisper_paperstyle_stitch10_20260709_074502"),
]
for tag, run in RUNS:
    ref = list(csv.DictReader(open(f"{R}/{run}/manifests/references.csv")))[0]
    n = ref.get("stitched_reference_count") or "1"
    print(f"== {tag}: reference {float(ref['duration_sec']):.1f}s, selection={ref.get('selection')}, clips={n}, "
          f"words={len(ref['transcript'].split())}")
    if tag.startswith("stitch"):
        a = json.load(open(f"{R}/{run}/manifests/stitched_references_{tag}_audit.json"))["speakers"]["bingge"]
        d = [round(float(x), 1) for x in a["selected_durations_sec"]]
        print(f"   clip durations {d}; strict-QC candidates {a['candidate_count_strict']}; relaxed peak {a['used_relaxed_peak']}")

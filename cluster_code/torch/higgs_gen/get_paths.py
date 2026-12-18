import csv
import glob
import json

pairs5 = {p["norm"]: p for p in json.load(open("/scratch/pa2753/tts_eval/pairs_gen_R1_stitch5_s1.json"))}
pairs10 = {p["norm"]: p for p in json.load(open("/scratch/pa2753/tts_eval/pairs_gen_R1b_stitch10_s1.json"))}
pairslp = {p["norm"]: p for p in json.load(open("/scratch/pa2753/tts_eval/pairs_gen_LP_low5_s1.json"))}

wanted = ["they have faith", "what is it for", "they are going outside",
          "i did not get your point", "what did you do about that", "when will we get the schedule"]

print("### BINGGE")
for w in wanted:
    p5, p10, plp = pairs5[w], pairs10[w], pairslp[w]
    print(w, "|", p5["transcript"])
    print("  real:", p5["real_path"])
    print("  st5 :", p5["syn_path"])
    print("  st10:", p10["syn_path"])
    print("  lp5 :", plp["syn_path"])

print("\n### M04")
p2r = json.load(open("/scratch/pa2753/gen_runs/M_median1_s1/manifests/prompt_to_real.json"))
real_by_path = {r["audio_path"]: r for r in csv.DictReader(open("/scratch/pa2753/gen_runs/M_median1_s1/manifests/real_manifest.csv"))}
m1 = {r["prompt_id"]: r for f in glob.glob("/scratch/pa2753/gen_runs/M_median1_s1/synthetic/metadata/*.csv") for r in csv.DictReader(open(f))}
m5 = {r["prompt_id"]: r for f in glob.glob("/scratch/pa2753/gen_runs/M_median5_s1/synthetic/metadata/*.csv") for r in csv.DictReader(open(f))}
wanted_m04 = ["just one side got wet.", "i was conscious all the time."]
seen = set()
for pid, real_path in p2r.items():
    if pid in m1 and pid in m5 and real_path in real_by_path:
        r = real_by_path[real_path]
        norm = r["transcript"].strip().lower().rstrip(".")
        key = norm
        if any(w.rstrip(".") == norm for w in wanted_m04) and key not in seen:
            seen.add(key)
            print(r["transcript"], "|", real_path, "|", m1[pid]["audio_path"], "|", m5[pid]["audio_path"])

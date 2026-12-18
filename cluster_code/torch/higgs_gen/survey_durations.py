import csv
import json

pairs5 = {p["norm"]: p for p in json.load(open("/scratch/pa2753/tts_eval/pairs_gen_R1_stitch5_s1.json"))}
pairs10 = {p["norm"]: p for p in json.load(open("/scratch/pa2753/tts_eval/pairs_gen_R1b_stitch10_s1.json"))}
pairslp = {p["norm"]: p for p in json.load(open("/scratch/pa2753/tts_eval/pairs_gen_LP_low5_s1.json"))}
common = sorted(set(pairs5) & set(pairs10) & set(pairslp))

pros = {}
for v in ["R1_stitch5_s1", "R1b_stitch10_s1", "LP_low5_s1"]:
    rows = list(csv.DictReader(open(f"/scratch/pa2753/tts_eval/out_v2/gen_{v}/per_utterance.csv")))
    pros[v] = {r["audio_path"]: float(r["duration_sec"]) for r in rows if r["group"] == "synthetic" and not r["error"]}

rows_real = list(csv.DictReader(open("/scratch/pa2753/tts_eval/out_v2/gen_R1_stitch5_s1/per_utterance.csv")))
real_dur = {r["audio_path"]: float(r["duration_sec"]) for r in rows_real if r["group"] == "real" and not r["error"]}

out = []
for k in common:
    p5, p10, plp = pairs5[k], pairs10[k], pairslp[k]
    rd = real_dur.get(p5["real_path"])
    d5 = pros["R1_stitch5_s1"].get(p5["syn_path"])
    d10 = pros["R1b_stitch10_s1"].get(p10["syn_path"])
    dlp = pros["LP_low5_s1"].get(plp["syn_path"])
    if None in (rd, d5, d10, dlp):
        continue
    n = len(p5["transcript"].split())
    out.append((n, rd, d5, d10, dlp, p5["transcript"], p5["real_path"], p5["syn_path"], p10["syn_path"], plp["syn_path"]))

out.sort(key=lambda x: x[0])
print(f"{'n':>2} {'real':>6} {'st5':>6} {'st10':>6} {'lp5':>6} | text")
for row in out[::5][:45]:
    n, rd, d5, d10, dlp, t = row[:6]
    print(f"{n:>2} {rd:6.2f} {d5:6.2f} {d10:6.2f} {dlp:6.2f} | {t[:55]}")

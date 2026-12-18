import csv
import numpy as np

pb = {r["transcript"][:40]: r for r in
      csv.DictReader(open("/scratch/pa2753/pb_eval/out/patient_syn_dartp/items_scored.csv"))
      if r["severity"] == "patient_stitch10"}
hub = {r["transcript"][:40]: r for r in
       csv.DictReader(open("/scratch/pa2753/tts_eval/out_v2/patient_paperstyle_stitch10/neural_per_utterance.csv"))
       if r["group"] == "synthetic"}

joined = []
for k, p in pb.items():
    h = hub.get(k)
    if h and p["artp"] and p["dartp"] and h["wer"]:
        joined.append((float(p["artp"]), float(p["dartp"]), float(h["wer"])))

print(f"matched {len(joined)}/{len(pb)} clips between PathBench items and HuBERT WER")
a = np.array([j[0] for j in joined])
d = np.array([j[1] for j in joined])
w = np.array([j[2] for j in joined])
print(f"corr(WER, ArtP)  = {np.corrcoef(w, a)[0,1]:+.3f}   (should be negative: bad-ASR clips should score low on ArtP)")
print(f"corr(WER, DArtP) = {np.corrcoef(w, d)[0,1]:+.3f}   (should be negative if DArtP tracks intelligibility)")

# Split into "garbled" (WER >= 0.9, i.e. HuBERT basically got nothing right) vs "ok"
garbled = w >= 0.9
print(f"\n{garbled.sum()}/{len(w)} clips are garbled by HuBERT (WER>=0.9)")
print(f"  ArtP  on garbled: {a[garbled].mean():.3f}   on ok: {a[~garbled].mean():.3f}")
print(f"  DArtP on garbled: {d[garbled].mean():.3f}   on ok: {d[~garbled].mean():.3f}")
print(f"  (a metric that tracks intelligibility should score garbled clips LOWER than ok clips)")

# same check on stitch5, for comparison
pb5 = {r["transcript"][:40]: r for r in
       csv.DictReader(open("/scratch/pa2753/pb_eval/out/patient_syn_dartp/items_scored.csv"))
       if r["severity"] == "patient_stitch5"}
hub5 = {r["transcript"][:40]: r for r in
        csv.DictReader(open("/scratch/pa2753/tts_eval/out_v2/patient_paperstyle_stitch5/neural_per_utterance.csv"))
        if r["group"] == "synthetic"}
joined5 = [(float(p["artp"]), float(p["dartp"]), float(hub5[k]["wer"]))
           for k, p in pb5.items() if k in hub5 and p["artp"] and p["dartp"] and hub5[k]["wer"]]
a5 = np.array([j[0] for j in joined5]); d5 = np.array([j[1] for j in joined5]); w5 = np.array([j[2] for j in joined5])
print(f"\n[stitch5 for comparison] matched {len(joined5)}")
print(f"corr(WER, ArtP)  = {np.corrcoef(w5, a5)[0,1]:+.3f}")
print(f"corr(WER, DArtP) = {np.corrcoef(w5, d5)[0,1]:+.3f}")

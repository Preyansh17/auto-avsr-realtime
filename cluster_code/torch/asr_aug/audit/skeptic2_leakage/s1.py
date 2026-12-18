import json, csv, os
d=json.load(open("/scratch/pa2753/higgs_ft/data/splits.json"))
L="/scratch/pa2753/avsr_realtime/labels/splitv1/merged/"
def stems(sp):
    return {os.path.splitext(os.path.basename(r[1]))[0]: r[1] for r in csv.reader(open(L+sp+"_spm1023.csv"))}
asr={sp:stems(sp) for sp in ["train","val","test"]}
for sp in asr: print(sp, len(asr[sp]))
clipstem={u: os.path.splitext(os.path.basename(c["audio_path"]))[0] for u,c in d["clips"].items()}
for tsp in ["tts_train","tts_val","tts_test"]:
    ss=[clipstem[u] for u in d[tsp]]
    print(tsp, len(ss), {a: sum(s in asr[a] for s in ss) for a in asr})
dropped=[clipstem.get(u) for u in d["asr_dropped_utt_ids"]]
print("dropped in clips?", sum(u in d["clips"] for u in d["asr_dropped_utt_ids"]))
allc=set(clipstem.values())
print("clips vs val", len(allc & set(asr["val"])), "vs test", len(allc & set(asr["test"])), "vs train", len(allc & set(asr["train"])))
# which val in which tts split
for tsp in ["tts_val","tts_test"]:
    print(tsp, [clipstem[u] for u in d[tsp] if clipstem[u] in asr["val"]])
# manifest_split of the val-in-tts_train clips
from collections import Counter
print(Counter(d["clips"][u]["manifest_split"] for u in d["tts_train"]))
print(Counter((d["clips"][u]["manifest_split"], clipstem[u] in asr["val"]) for u in d["tts_train"]))
# path dirs
print(Counter(os.path.dirname(c["audio_path"]).split("/")[-1] for c in d["clips"].values()))

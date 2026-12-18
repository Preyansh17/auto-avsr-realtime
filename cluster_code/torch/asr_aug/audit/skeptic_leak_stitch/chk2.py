import json, csv, collections
sp_ = json.load(open("/scratch/pa2753/higgs_ft/data/splits.json"))
print({k:(len(v) if hasattr(v,"__len__") else v) for k,v in sp_.items()})
clips = sp_["clips"]
asr = {}
for r in csv.DictReader(open("/scratch/th3482/LipVideoData/patient_legal298_legacy96_split_v1/split_assignments.csv")):
    asr[r["rel_path"].rsplit("/",1)[-1].rsplit(".",1)[0]] = r["split"]
for part in ["tts_train","tts_val","tts_test"]:
    c = collections.Counter()
    for u in sp_[part]:
        b = clips[u]["audio_path"].rsplit("/",1)[-1].rsplit(".",1)[0]
        c[asr.get(b,"notinASR")] += 1
    print(part, dict(c))
refs = json.load(open("/scratch/pa2753/higgs_ft/refs/refs_ft.json"))["refs"]
for u in refs["ft_stitch5"]["source_utt_ids"]:
    b = clips[u]["audio_path"].rsplit("/",1)[-1].rsplit(".",1)[0]
    print(u, [p for p in ["tts_train","tts_val","tts_test"] if u in sp_[p]], asr.get(b), b)

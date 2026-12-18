import csv, hashlib, json, collections, os
sp=json.load(open("/scratch/pa2753/higgs_ft/data/splits.json"))
man=list(csv.DictReader(open("/scratch/th3482/TORGO/runs/patient_higgs_whisper_20260702_072656/manifests/patient_real_manifest.csv")))
tag={}
for k in ("tts_train","tts_val","tts_test"):
    for u in sp[k]: tag[u]=k
for u in sp["asr_dropped_utt_ids"]: tag[u]="ASR_TEST"
h=collections.defaultdict(list); tot=0
for r in man:
    b=open(r["audio_path"],"rb").read(); tot+=len(b)
    h[hashlib.md5(b).hexdigest()].append((r["utt_id"][:8],tag[r["utt_id"]],r["norm_transcript"]))
d={k:v for k,v in h.items() if len(v)>1}
print("files",len(man),"MB read %.1f"%(tot/1e6),"byte-identical groups",len(d))
for k,v in d.items(): print(v)

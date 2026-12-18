import csv, json, re, collections
def norm(text):
    text = text.replace("﻿", " ")
    text = re.sub(r"\[[^\]]+\]", " ", text)
    text = re.sub(r"[^A-Za-z0-9']+", " ", text)
    return re.sub(r"\s+", " ", text).strip().lower()
B="/scratch/th3482/LipVideoData/patient_legal298_legacy96_split_v1"
asr=list(csv.DictReader(open(B+"/split_assignments.csv")))
S={}
for d in ("legal","legacy"):
    for s in ("train","val","test"):
        S[(d,s)]={norm(r["transcript"]) for r in asr if r["domain"]==d and r["split"]==s}
for d in ("legal","legacy"):
    print(d,"val&train sentences",len(S[(d,"val")]&S[(d,"train")]),"of",len(S[(d,"val")]),"| test&train",len(S[(d,"test")]&S[(d,"train")]),"of",len(S[(d,"test")]), "| val&test", len(S[(d,"val")]&S[(d,"test")]))
allv=S[("legal","val")]|S[("legacy","val")]
allt=S[("legal","train")]|S[("legacy","train")]
print("merged val sentences also in ASR train sentences:",len(allv&allt),"of",len(allv))
# cross-domain
print("legal-val & legacy-*:", len(S[("legal","val")]&(S[("legacy","train")]|S[("legacy","test")])))
sp=json.load(open("/scratch/pa2753/higgs_ft/data/splits.json"))
clips=sp["clips"]
import itertools
m=list(csv.DictReader(open("/scratch/th3482/TORGO/runs/patient_higgs_whisper_20260702_072656/manifests/patient_real_manifest.csv")))
print("manifest cols",list(m[0].keys()))
mv={norm(r["transcript"]) for r in m if r["split"]=="val"}
print("manifest val sentences",len(mv),"overlap with ASR val",len(mv&allv),"ASR test",len(mv&(S[("legal","test")]|S[("legacy","test")])), "ASR train", len(mv&allt))
# does manifest have a clip-level mapping to ASR split? ASR val sentences within manifest val clips
asrtest=S[("legal","test")]|S[("legacy","test")]
print("manifest clips total",len(m),"manifest sentences in ASR train/val/test:",
  len({norm(r['transcript']) for r in m}&allt),len({norm(r['transcript']) for r in m}&allv),len({norm(r['transcript']) for r in m}&asrtest))
# clip counts: ASR val clips whose sentences in tts_train, and in what multiplicity
cnt=collections.Counter(clips[u]["norm"] for u in sp["tts_train"])
vs=[(s,cnt[s]) for s in allv if cnt[s]]
print("ASR-val sentences present in tts_train, clip multiplicity histogram", collections.Counter(c for _,c in vs))
# is the audio the patient's same audio? compare audio paths to asr rel_paths basename
import os
bn={os.path.basename(r["rel_path"]) for r in asr}
print("manifest audio basenames sample", [os.path.basename(r["audio_path"]) for r in m[:2]])

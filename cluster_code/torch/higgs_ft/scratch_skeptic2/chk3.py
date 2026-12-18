import csv, json, re, collections, glob, os
def norm(text):
    text = text.replace("﻿", " ")
    text = re.sub(r"\[[^\]]+\]", " ", text)
    text = re.sub(r"[^A-Za-z0-9']+", " ", text)
    return re.sub(r"\s+", " ", text).strip().lower()
L="/scratch/pa2753/avsr_realtime/labels"
sp=json.load(open("/scratch/pa2753/higgs_ft/data/splits.json"))
clips=sp["clips"]
tn={k:{clips[u]["norm"] for u in sp[k]} for k in ("tts_train","tts_val","tts_test")}
dropped={clips.get(u,{}).get("norm") for u in sp["asr_dropped_utt_ids"]}
# need norms for dropped: they are not in clips (live only) -> recompute from manifest
m=list(csv.DictReader(open("/scratch/th3482/TORGO/runs/patient_higgs_whisper_20260702_072656/manifests/patient_real_manifest.csv")))
mn={r["utt_id"]:norm(r["transcript"]) for r in m}
dropped={mn[u] for u in sp["asr_dropped_utt_ids"]}
B="/scratch/th3482/LipVideoData/patient_legal298_legacy96_split_v1"
asr=list(csv.DictReader(open(B+"/split_assignments.csv")))
v1test={norm(r["transcript"]) for r in asr if r["split"]=="test"}
v1testlegal={norm(r["transcript"]) for r in asr if r["split"]=="test" and r["domain"]=="legal"}
print("sample header", open(L+"/legal_only/test30_from_train_spm1023.csv").readline()[:300])
def sents(path):
    rows=list(csv.reader(open(path)))
    out=[]
    for r in rows:
        # find transcript field: label csv columns likely dataset,rel,len,tokens ; transcript maybe from basename
        out.append(r)
    return out
rows=sents(L+"/legal_only/test30_from_train_spm1023.csv")
print(len(rows), rows[0])
print("=====")
bn2tr={}
bn2split={}
for r in asr:
    b=os.path.basename(r["rel_path"]); bn2tr[(r["domain"],b)]=norm(r["transcript"]); bn2split[b]=(r["domain"],r["split"])
bn_tr_any={os.path.basename(r["rel_path"]):norm(r["transcript"]) for r in asr}
def load(path):
    return [os.path.basename(r[1]) for r in csv.reader(open(path)) if len(r)>1]
v1test_bn={os.path.basename(r["rel_path"]) for r in asr if r["split"]=="test"}
v1val_bn={os.path.basename(r["rel_path"]) for r in asr if r["split"]=="val"}
files=[]
for d in ("legal_only","merged","legacy_only"):
    files+=sorted(glob.glob(f"{L}/{d}/*.csv"))
alltts=tn["tts_train"]
for f in files:
    bns=load(f)
    found=[b for b in bns if b in bn_tr_any]
    trs=[bn_tr_any[b] for b in found]
    print(os.path.relpath(f,L), "n",len(bns), "in-v1-test",sum(b in v1test_bn for b in bns), "in-v1-val",sum(b in v1val_bn for b in bns),
          "| sent in tts_train",sum(t in alltts for t in set(trs)),"/",len(set(trs)), "| in ASR-test-dropped",sum(t in dropped for t in set(trs)))

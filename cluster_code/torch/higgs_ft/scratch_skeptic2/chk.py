import csv, json, re, collections
def norm(text):
    text = text.replace("﻿", " ")
    text = re.sub(r"\[[^\]]+\]", " ", text)
    text = re.sub(r"[^A-Za-z0-9']+", " ", text)
    return re.sub(r"\s+", " ", text).strip().lower()
B="/scratch/th3482/LipVideoData/patient_legal298_legacy96_split_v1"
asr=list(csv.DictReader(open(B+"/split_assignments.csv")))
sp=json.load(open("/scratch/pa2753/higgs_ft/data/splits.json"))
clips=sp["clips"]
tn={k:{clips[u]["norm"] for u in sp[k]} for k in ("tts_train","tts_val","tts_test")}
print("splits clips", {k:len(sp[k]) for k in ("tts_train","tts_val","tts_test")}, "dropped", len(sp["asr_dropped_utt_ids"]))
print("log", json.dumps(sp["log"])[:600])
allnorm_clips=collections.Counter()
for r in asr:
    pass
for d in ("legal","legacy"):
    for s in ("train","val","test"):
        S={norm(r["transcript"]) for r in asr if r["domain"]==d and r["split"]==s}
        print(d,s,len(S),"in tts_train",len(S&tn["tts_train"]),"val",len(S&tn["tts_val"]),"test",len(S&tn["tts_test"]),"dropped(not in live)",len(S-set().union(*tn.values())))
for s in ("val","test"):
    S={norm(r["transcript"]) for r in asr if r["split"]==s}
    ncl=sum(1 for u in sp["tts_train"] if clips[u]["norm"] in S)
    print("ALL domains",s,len(S),"in tts_train",len(S&tn["tts_train"]),"clips in train",ncl,"val",len(S&tn["tts_val"]),"test",len(S&tn["tts_test"]))
# labels dir equality
for dom in ("legal","legacy","merged"):
    for s in ("test","val"):
        rows=list(csv.reader(open(f"{B}/labels/{dom}/{s}.csv")))
        print(dom,s,len(rows), rows[0][:3] if rows else None)

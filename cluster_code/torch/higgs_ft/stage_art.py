import csv, json, random, re, os, shutil, wave, collections
H="/scratch/pa2753/higgs_ft"; G="/scratch/pa2753/gen_runs"
OUT=f"{H}/artifact_stage"; os.makedirs(f"{OUT}/audio",exist_ok=True)
norm=lambda s: re.sub(r"[^a-z0-9' ]","",s.lower()).strip()
import soundfile as sf
def dur(p):
    i=sf.info(p); return i.frames/i.samplerate
rows=list(csv.DictReader(open(f"{H}/exp_K/pb_items_all.csv")))
real=collections.defaultdict(list); syn=collections.defaultdict(dict)
for r in rows:
    n=norm(r["transcript"])
    if r["source"]=="real": real[n].append(r["audio_path"])
    else: syn[r["severity"]][n]=r["audio_path"]
folds=json.load(open(f"{H}/data/cv/cv_folds.json"))["folds"]
sent_fold={n:int(k) for k,v in folds.items() for n in v["sentences"]}
sp=json.load(open(f"{H}/data/splits.json")); test_norms={sp["clips"][u]["norm"] for u in sp["tts_test"]}
def ed(a,b):
    d=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        p,d[0]=d[0],i
        for j,y in enumerate(b,1): p,d[j]=d[j],min(d[j]+1,d[j-1]+1,p+(x!=y))
    return d[-1]
trainw={}
for k in range(5):
    s=json.load(open(f"{H}/data/cv/splits_cv{k}.json")); trainw[k]=[c["norm"].split() for u,c in s["clips"].items() if u in set(s["tts_train"])]
def cols(n,k):
    return {"real":real[n][0],"z5":syn["R1_stitch5_s1"].get(n),"lp5":syn["LP_low5_s1"].get(n),
      **{x:syn[f"FT_{x}_cv{k}_ft_stitch5_tts_test_s1"].get(n) for x in ("A_r16","B_r64","C_r16_lr5e-5")}}
cand=[]
for n,k in sorted(sent_fold.items()):
    if n in test_norms or n not in real or not 4<=len(n.split())<=9: continue
    if min(ed(n.split(),t) for t in trainw[k])<2: continue
    c=cols(n,k)
    if all(c.values()): cand.append((n,k,c))
print("candidates",len(cand))
random.Random(20261008).shuffle(cand)
man={"k":[], "oov":[]}; i=0
def put(p):
    global i; i+=1; f=f"{i:02d}.wav"; shutil.copy(p,f"{OUT}/audio/{f}"); return {"f":f,"d":round(dur(p),1)}
for n,k,c in cand[:8]:
    man["k"].append({"text":n,"fold":k,**{key:put(p) for key,p in c.items()}})
o=list(csv.DictReader(open(f"{H}/oov_probe/B_r64_best_ft_stitch5_oov_sentences_s1/oov_clips.csv")))
byid={r["prompt_id"]:r for r in o if r["role"]=="ft"}
ids=sorted(byid); random.Random(20261008).shuffle(ids)
for pid in ids[:5]:
    d=lambda run:f"{G}/{run}_ft_stitch5_oov_sentences_s1/synthetic/audio/bingge/train/{pid}.wav"
    runs={"zs":"FT_zs","A_r16":"FT_A_r16_best","B_r64":"FT_B_r64_best","C_r16_lr5e-5":"FT_C_r16_lr5e-5_best"}
    man["oov"].append({"text":byid[pid]["transcript"],**{k:put(d(v)) for k,v in runs.items()}})
json.dump(man,open(f"{OUT}/manifest.json","w"),indent=1)
print(i,"clips"); os.system(f"du -sh {OUT}/audio")

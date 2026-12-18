import json, os, glob, torch, collections
D="/scratch/pa2753/higgs_ft/data"
sp=json.load(open(D+"/splits.json")); idx=json.load(open(D+"/codes_index.json"))
files={os.path.basename(f)[:-3] for f in glob.glob(D+"/codes/*.pt")}
live=set(sp["tts_train"]+sp["tts_val"]+sp["tts_test"])
print("code files",len(files),"== live ids:",files==live,"| index keys == live:",set(idx)==live,"| dropped ASR ids with code file:",len(files&set(sp["asr_dropped_utt_ids"])))
mn,mx=10**9,-10**9; dt=collections.Counter(); shp=collections.Counter(); bad=[]; ratio=[]
for u in sorted(live):
    c=torch.load(D+"/codes/%s.pt"%u)
    dt[str(c.dtype)]+=1; shp[c.shape[0]]+=1
    mn=min(mn,int(c.min())); mx=max(mx,int(c.max()))
    if c.shape[1]!=idx[u]: bad.append(u)
    ratio.append(c.shape[1]/(sp["clips"][u]["duration_sec"]*25))
print("dtypes",dict(dt),"n_codebooks",dict(shp),"value range",mn,mx,"(int16 max 32767; codebook size 1024 -> max 1023)","index mismatches",len(bad))
print("frames/(dur*25): min %.3f max %.3f"%(min(ratio),max(ratio)))
tot=sum(idx[u] for u in sp["tts_train"])/25/60; print("train minutes by frames %.2f vs by duration %.2f"%(tot,sum(sp["clips"][u]["duration_sec"] for u in sp["tts_train"])/60))
print("splits sizes in index:",{k:len([u for u in sp[k] if u in idx]) for k in ("tts_train","tts_val","tts_test")})

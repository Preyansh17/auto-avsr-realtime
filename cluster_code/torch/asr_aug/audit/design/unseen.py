import sys, json
sys.path.insert(0,"/scratch/pa2753/asr_aug/code")
import report as R
B="/scratch/pa2753/asr_aug/runs"
forb=set(json.load(open("/scratch/pa2753/asr_aug/data/audit.json"))["forbidden_words"])
t=R.load(f"{B}/whisper_R_seed1/test_hyps.tsv")
uns=[u for u in t if forb & set(t[u]["ref"])]
print("unseen words total:",sum(t[u]["n"] for u in uns))
for model,arms in (("nemotron",["R","S","M0.5"]),("whisper",["R","S","M0.5","A0.5","D0.5"])):
  for u in uns:
    print("--",model," ".join(t[u]["ref"]))
    for a in arms:
        for s in (1,2,3):
            d=R.load(f"{B}/{model}_{a}_seed{s}/test_hyps.tsv"); r=[v for k,v in d.items() if k.rsplit(".",1)[0]==u.rsplit(".",1)[0]][0]
            print("   %s%d: err=%d hyp=%s" % (a, s, r["err"], " ".join(r["hyp"])))

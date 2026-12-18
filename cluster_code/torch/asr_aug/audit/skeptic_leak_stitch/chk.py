import csv, json, re, collections
import sentencepiece as spm
sp = spm.SentencePieceProcessor(model_file="/home/pa2753/auto-avsr-realtime/spm/spm_unigram_1023.model")
L = "/scratch/pa2753/avsr_realtime/labels/splitv1/merged/%s_spm1023.csv"
words = {}
paths = {}
for s in ["train","val","test"]:
    w = collections.Counter(); ps=set()
    for r in csv.reader(open(L % s)):
        t = sp.decode([int(x) for x in r[3].split()]).lower()
        w.update(t.split()); ps.add(r[1].rsplit("/",1)[-1].rsplit(".",1)[0])
    words[s]=w; paths[s]=ps
print("but in train:", words["train"].get("but",0), "val:", words["val"].get("but",0), "test:", words["test"].get("but",0))
print("val-only words:", sorted(set(words["val"])-set(words["train"])))
print("test-only words:", sorted(set(words["test"])-set(words["train"])))
refs = json.load(open("/scratch/pa2753/higgs_ft/refs/refs_ft.json"))["refs"]
for k,v in refs.items():
    out = collections.defaultdict(list)
    for p in v.get("source_audio_paths",[]):
        b = p.rsplit("/",1)[-1].rsplit(".",1)[0]
        hit = [s for s in paths if b in paths[s]]
        out[",".join(hit) or "other"].append(b)
    print(k, {a: len(b) for a,b in out.items()}, {a:b for a,b in out.items() if a!="train"})

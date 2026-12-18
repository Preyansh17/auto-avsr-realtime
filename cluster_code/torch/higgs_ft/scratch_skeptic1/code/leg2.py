import csv, sys, os, re, json, collections
sys.path.insert(0, "/scratch/pa2753/higgs_gen")
from gen_higgs import normalize_text
sp = json.load(open("/scratch/pa2753/higgs_ft/scratch_skeptic1/data/splits.json")); clips = sp["clips"]
n2s = collections.defaultdict(set)
for k in ("tts_train","tts_val","tts_test"):
    for u in sp[k]: n2s[clips[u]["norm"]].add(k)
def sent(p):
    m = re.match(r"^(?:\d+_)?(.*?)_\d+-\d+_", os.path.basename(p)); return normalize_text(m.group(1))
rows = list(csv.reader(open("/scratch/pa2753/avsr_realtime/labels/legacy_only/test10_from_train_spm1023.csv")))
for r in rows: print(sent(r[1]), sorted(n2s.get(sent(r[1]), {"NOT_IN_TTS"})))

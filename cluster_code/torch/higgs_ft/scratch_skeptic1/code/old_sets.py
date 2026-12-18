import csv, json, sys, collections, re, os, glob
sys.path.insert(0, "/scratch/pa2753/higgs_gen")
from gen_higgs import normalize_text
sp = json.load(open("/scratch/pa2753/higgs_ft/scratch_skeptic1/data/splits.json"))
clips = sp["clips"]
norm2split = collections.defaultdict(list)
for k in ("tts_train", "tts_val", "tts_test"):
    for u in sp[k]:
        norm2split[clips[u]["norm"]].append(k)
asr = list(csv.DictReader(open("/scratch/th3482/LipVideoData/patient_legal298_legacy96_split_v1/split_assignments.csv")))
sets = {(r["domain"], r["split"]): set() for r in asr}
for r in asr: sets[(r["domain"], r["split"])].add(normalize_text(r["transcript"]))
def sent_from_rel(p):
    b = os.path.basename(p)
    m = re.match(r"^\d+_(.*)_\d+-\d+_repeat\d+_", b)
    return normalize_text(m.group(1)) if m else None
base = "/scratch/pa2753/avsr_realtime/labels/legal_only"
for f in sorted(glob.glob(base + "/*.csv")):
    rows = list(csv.reader(open(f)))
    s = {sent_from_rel(r[1]) if len(r) > 1 and not r[0].startswith("patient_retinaface") else sent_from_rel(r[1] if len(r)>1 else r[0]) for r in rows}
    s.discard(None)
    cnt = collections.Counter()
    for n in s:
        cnt[",".join(sorted(set(norm2split.get(n, ["NOT_IN_TTS(dropped/absent)"]))))] += 1
    eq = [k for k, v in sets.items() if v == s]
    print(os.path.basename(f), "rows", len(rows), "sentences", len(s), dict(cnt), "== split_v1", eq)

import csv, sys, os, re, glob, collections, json
sys.path.insert(0, "/scratch/pa2753/higgs_gen")
from gen_higgs import normalize_text
asr = list(csv.DictReader(open("/scratch/th3482/LipVideoData/patient_legal298_legacy96_split_v1/split_assignments.csv")))
S = collections.defaultdict(set)
for r in asr: S[(r["domain"], r["split"])].add(normalize_text(r["transcript"]))
def sent(p):
    m = re.match(r"^(?:\d+_)?(.*?)_\d+-\d+_", os.path.basename(p)); return normalize_text(m.group(1)) if m else None
for f in sorted(glob.glob("/scratch/pa2753/avsr_realtime/labels/legacy_only/*.csv")):
    rows = list(csv.reader(open(f)))
    s = {sent(r[1]) for r in rows} - {None}
    print(os.path.basename(f), len(rows), len(s), [k for k, v in S.items() if v == s])

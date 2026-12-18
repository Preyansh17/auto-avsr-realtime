import csv, sys, re
sys.path.insert(0, "/home/pa2753/auto-avsr-realtime")
from asr_baselines.metrics import normalize
import sentencepiece as spm
sp = spm.SentencePieceProcessor(model_file="/home/pa2753/auto-avsr-realtime/spm/spm_unigram_1023.model")
L = "/scratch/pa2753/avsr_realtime/labels/splitv1/merged"
def load(split):
    return [normalize(sp.decode([int(x) for x in r[3].split()])) for r in csv.reader(open(f"{L}/{split}_spm1023.csv"))]
tr, va, te = load("train"), load("val"), load("test")
sys.path.insert(0, "/scratch/pa2753/asr_aug/code")
import build_sentences as b
phrases = set()
for v, objs in b.A_VT.items():
    for o in objs: phrases.add(f"{v} {o}"); phrases.add(o)
for x in b.A_TAIL + b.A_ADJ + b.A_NP3: phrases.add(x)
phrases |= {"confirm with us", "confirm it", "tell us", "tell my family", "how are you", "is my computer", "do you know", "when will", "can you", "what will"}
phrases = {p for p in phrases if len(p.split()) >= 2}
def has(S, p): return sum(bool(re.search(rf"(^| ){re.escape(p)}( |$)", s)) for s in S)
rows = [(p, has(tr, p), has(va, p), has(te, p)) for p in sorted(phrases)]
print("grammar multiword phrases absent from train but present in val/test:")
for p, a, v, t in rows:
    if a == 0 and (v or t): print(f"  {p!r}: train {a} val {v} test {t}")
print("count phrases: total", len(rows), "absent-from-train", sum(a == 0 for _, a, _, _ in rows),
      "of which in val/test", sum(a == 0 and (v or t) for _, a, v, t in rows))

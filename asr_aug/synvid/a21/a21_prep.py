"""A21 prep: screen text S100 (known-word DailyDialog) and pre-training text P (2,850 random DailyDialog), README A21.
Run with /scratch/pa2753/envs/idx2/bin/python. Reuses the A20 split root (a20/split) for every A21 run."""
import glob, json, os, random, sys
sys.path.insert(0, "/scratch/pa2753/synvid/t2m2/code")
from phonemize import item, norm
SV = "/scratch/pa2753/synvid"; O = f"{SV}/a21"; TH = "/scratch/th3482/Dysarthric_ASR/data/patients"
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
for d in ("S100", "P", "man", "logs", "runs"): os.makedirs(f"{O}/{d}", exist_ok=True)
train = jl(f"{SV}/a20/split/roles/a20_R_train.jsonl")
uniq = {r["take_id"] for r in train}; vocab = {w for r in train for w in norm(r["norm"])}
txt = lambda r: [r.get(k) for k in ("raw_sentence", "transcript", "norm", "text") if isinstance(r.get(k), str)]
block = set()  # A18 leak rule: exact (lowercased) or normalised match with any role file, V0 T / val, or the pool
files = glob.glob(f"{TH}/splits/*/roles/*.jsonl") + [f"{SV}/v0/split/roles/v0_T.jsonl", f"{SV}/v0/split/roles/v0_val.jsonl", f"{SV}/t2m2/pool/pool.jsonl"]
for f in files:
    try: rs = jl(f)
    except Exception as e: print("skip", f, e); continue
    for r in rs:
        for t in txt(r): block |= {t.strip().lower(), " ".join(norm(t))}
known, other, seen = [], [], set()
for r in jl(f"{SV}/t2m2/text/dd_pool.jsonl"):
    ws = norm(r["norm"]); t = " ".join(ws)
    if not (3 <= len(ws) <= 10) or t in seen: continue
    seen.add(t)
    if t in block or r["text"].strip().lower() in block: continue
    (known if all(w in vocab for w in ws) else other).append(t)
assert len(known) >= 100, len(known)
random.Random(20261201).shuffle(known); s100 = known[:100]
rest = sorted(set(known[100:]) | set(other)); random.Random(20261202).shuffle(rest); p = rest[:2850]
assert len(p) == 2850 and not set(p) & set(s100)
for name, pick, tag in (("S100", s100, "s"), ("P", p, "p")):
    with open(f"{O}/{name}/items.jsonl", "w") as f:
        for j, t in enumerate(pick): f.write(json.dumps(item(f"a21{tag}_{j:04d}", t)) + "\n")
rep = dict(unique_real=len(uniq), vocab=len(vocab), block_texts=len(block), known_candidates=len(known), other_candidates=len(other),
           S100=len(s100), S100_words=sum(len(t.split()) for t in s100), P=len(p), P_known_word=sum(all(w in vocab for w in t.split()) for t in p),
           P_new_word_types=len({w for t in p for w in t.split()} - vocab))
json.dump(rep, open(f"{O}/prep_report.json", "w"), indent=1); print(json.dumps(rep))

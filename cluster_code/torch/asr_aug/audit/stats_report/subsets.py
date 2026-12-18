import csv, json, string, collections, os
import sentencepiece as spm
sp = spm.SentencePieceProcessor(model_file="/home/pa2753/auto-avsr-realtime/spm/spm_unigram_1023.model")
L = "/scratch/pa2753/avsr_realtime/labels/splitv1/merged"
PUN = set(string.punctuation)
norm = lambda t: "".join(" " if c in PUN else c for c in t.lower()).split()
sents = {}
for s in ("train", "val", "test"):
    rows = list(csv.reader(open(f"{L}/{s}_spm1023.csv")))
    out = []
    for r in rows:
        ids = [int(x) for x in r[3].split()] if len(r) > 3 and r[3].strip() else []
        out.append((r[0], r[1], " ".join(norm(sp.decode(ids))) if ids else ""))
    sents[s] = out
    print(s, "rows", len(out), "empty", sum(1 for o in out if not o[2]), "unique texts", len({o[2] for o in out}),
          "by dataset", collections.Counter(o[0] for o in out))
V = {s: {w for o in sents[s] for w in o[2].split()} for s in sents}
print("train vocab", len(V["train"]), "val", len(V["val"]), "test", len(V["test"]))
forb = (V["val"] | V["test"]) - V["train"]
print("forbidden (val|test - train):", sorted(forb))
print("  in val only:", sorted(V["val"] - V["train"] - V["test"]), " in test:", sorted(V["test"] - V["train"]))
audit = json.load(open("/scratch/pa2753/asr_aug/data/audit.json"))
print("audit.json forbidden:", audit["forbidden_words"], "equal:", set(audit["forbidden_words"]) == forb)
tt = {o[2] for o in sents["train"]}
for s in ("val", "test"):
    print(f"{s}: sentences whose exact text appears in train: {sum(o[2] in tt for o in sents[s])}/{len(sents[s])}")
print("test sentences with forbidden words:")
for o in sents["test"]:
    f = forb & set(o[2].split())
    if f: print("   ", o[0], "|", o[2], "|", sorted(f))
print("val sentences with forbidden words:")
for o in sents["val"]:
    f = forb & set(o[2].split())
    if f: print("   ", o[0], "|", o[2], "|", sorted(f))
# test sentences: how many test words are known; test words count
cnt = collections.Counter(w for o in sents["train"] for w in o[2].split())
print("test known-word sentences: min train freq of their rarest word distribution:",
      sorted(min(cnt[w] for w in o[2].split()) for o in sents["test"] if not forb & set(o[2].split())))
# also synthetic pools contain forbidden words?
for p in ("A", "B"):
    pool = json.load(open(f"/scratch/pa2753/asr_aug/data/pool_{p}.json"))
    texts = [x if isinstance(x, str) else (x.get("text") or x.get("sentence")) for x in (pool if isinstance(pool, list) else pool.get("sentences", pool))]
    ws = collections.Counter(w for t in texts for w in norm(t))
    print(f"pool {p}: n={len(texts)} forbidden hits={ {w: ws[w] for w in forb if ws[w]} } ; test-only-words-in-pool ...")
# kept synthetic CSVs: words present that are in test (known-word) but extremely rare in train

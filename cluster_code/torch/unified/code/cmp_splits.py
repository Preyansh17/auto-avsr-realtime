import csv, json, os, re, hashlib
import sentencepiece as spm
S = "/scratch/th3482/Dysarthric_ASR/data/patients/splits"
L = "/scratch/pa2753/multi_patient/labels"
sp = spm.SentencePieceProcessor(model_file="/home/pa2753/auto-avsr-realtime/spm/spm_unigram_1023.model")
norm = lambda t: re.sub(r"\s+", " ", re.sub(r"[^a-z' ]", " ", t.lower().replace("-", " "))).strip()
def role(path):
    return {(r["dataset_name"], r["rel_path"]): norm(r["transcript"]) for r in map(json.loads, open(path))}
def digest(d): return hashlib.md5(json.dumps(sorted(d.items())).encode()).hexdigest()[:8]
sets = [f"{p}_{s}" for p in ("s1", "s2") for s in ("train", "val", "test", "oov")]
print("== our label CSVs vs LATEST_combined (v6) roles")
for s in sets:
    R = role(f"{S}/LATEST_combined/roles/{s}.jsonl")
    ours = {(r[0], r[1]): norm(sp.decode([int(x) for x in r[3].split()])) for r in csv.reader(open(f"{L}/{s}_spm1023.csv"))}
    only_r, only_o = set(R) - set(ours), set(ours) - set(R)
    txt = sum(R[k] != ours[k] for k in set(R) & set(ours))
    print(f"{s}: roles {len(R)}, ours {len(ours)}, only-roles {len(only_r)}, only-ours {len(only_o)}, text mismatches {txt}")
    for k in list(set(R) & set(ours)):
        if R[k] != ours[k]: print("   text", k[1], "|", R[k], "|", ours[k]); break
print("== same role file across combined_v1..v6 (md5 of rows)")
for s in ("s1_test", "s1_oov", "s2_test", "s2_oov", "s1_val", "s2_val"):
    row = []
    for v in range(1, 7):
        p = f"{S}/combined_v{v}/roles/{s}.jsonl"
        row.append(f"v{v}:{digest(role(p)) if os.path.exists(p) else '-'}")
    print(s, " ".join(row))

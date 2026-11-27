import json, os, random, re
H = "/scratch/th3482/Dysarthric_ASR/runs/s3v34/home_eval_v1/bp"
P = "/scratch/th3482/Dysarthric_ASR/data/patients/splits/semg3_rcv_20261109_v1/roles"
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
W = lambda t: set(re.sub(r"[^a-z' ]", " ", t.lower()).split())
NUM = set("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand percent".split())
cls = {}
for k in range(5):
    nonhome = set().union(*[W(r["transcript"]) for role in ("s3_train", "s3ov_train", "real_all", "v34_train") for r in jl(f"{P}/rcv{k}_{role}.jsonl")])
    home = set().union(*[W(r["transcript"]) for r in jl(f"{P}/rcv{k}_home_train.jsonl")])
    for r in jl(f"{P}/rcv{k}_home_val.jsonl"):
        w = W(r["transcript"])
        c = "N numbers/percent" if w & NUM else "H word only in home_train" if (w - nonhome) & home else "U word unseen anywhere" if w - nonhome - home else "C all words in non-home training"
        cls[r["rel_path"]] = c
def load(arm, s, a):
    out = {}
    for k in range(5):
        p = f"{H}/{arm}/f{k}/seed{s}/a{a}/evaluation/rcv{k}_home_val.predictions.json"
        if os.path.exists(p): out.update({r["rel_path"]: r["edit_distance"] for r in json.load(open(p))})
    return out
def boot(d, n=10000):
    r = random.Random(0); bs = sorted(sum(d[r.randrange(len(d))] for _ in d) for _ in range(n)); return bs[int(.025*n)], bs[int(.975*n)]
from collections import Counter
print("clip classes:", dict(Counter(cls.values())))
for a in ("0.75", "1.0"):
    print(f"\n## a={a}")
    for A, B in [("hw2/rh4sp", "hw2/rc0sp"), ("hw2/rh4", "hw2/rc0")]:
        pa = [load(A, s, a) for s in (7, 1)]; pb = [load(B, s, a) for s in (7, 1)]
        keys = set(cls).intersection(*pa, *pb)
        print(f"{A} - {B} (n={len(keys)} clips, seeds 7+1):")
        for c in sorted(set(cls.values())):
            ks = sorted(x for x in keys if cls[x] == c)
            ea = sum(p[x] for p in pa for x in ks); eb = sum(p[x] for p in pb for x in ks)
            d = [sum(p[x] for p in pa) - sum(p[x] for p in pb) for x in ks]; lo, hi = boot(d)
            print(f"   {c:34s} clips {len(ks):3d} | {B.split('/')[1]} {eb:3d} -> {A.split('/')[1]} {ea:3d} | {ea-eb:+4d} [{lo:+d}, {hi:+d}]")

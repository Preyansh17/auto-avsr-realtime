"""Leakage audit part 1: text leakage (a, b) + real split overlaps. Read-only."""
import collections, csv, json, os, re, statistics, sys
import sentencepiece as spm

L = "/scratch/pa2753/avsr_realtime/labels/splitv1/merged"
D = "/scratch/pa2753/asr_aug/data"
SA = "/scratch/th3482/LipVideoData/patient_legal298_legacy96_split_v1/split_assignments.csv"
sp = spm.SentencePieceProcessor(model_file="/home/pa2753/auto-avsr-realtime/spm/spm_unigram_1023.model")


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z' ]", " ", s.lower())).strip()


def lev(a, b):
    prev = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1]))
        prev = cur
    return prev[-1]


def rows(p):
    return [l.split(",") for l in open(p).read().splitlines() if l.strip()]


def dec(tok):
    return sp.decode([int(t) for t in tok.split()])


lab = {s: [(r[0], r[1], norm(dec(r[3]))) for r in rows(f"{L}/{s}_spm1023.csv")] for s in ("train", "val", "test")}
S = {s: {t for _, _, t in v} for s, v in lab.items()}
print("label rows", {s: len(v) for s, v in lab.items()}, "unique sents", {s: len(v) for s, v in S.items()})
print("real split sentence overlaps: train&val", len(S["train"] & S["val"]), "train&test", len(S["train"] & S["test"]),
      "val&test", len(S["val"] & S["test"]))
# near-dup of test sentences in real train (pre-existing, informational)
for ho in ("val", "test"):
    near = [(t, min((lev(t.split(), r.split()), r) for r in S["train"])) for t in sorted(S[ho])]
    print(f"real-train min word-ED to each {ho} sentence: dist hist", collections.Counter(d for _, (d, _) in near))
    for t, (d, r) in near:
        if d <= 1:
            print(f"   {ho} '{t}'  ~ train '{r}' (ED {d})")

# consistency of split_assignments normalized_transcript vs SPM-decoded labels
sa = list(csv.DictReader(open(SA)))
sa_by = {(r["dataset_name"], r["rel_path"]): r for r in sa}
mism = 0
for s, v in lab.items():
    for ds, rel, t in v:
        r = sa_by.get((ds, rel))
        if r is None:
            print("label row not in split_assignments:", s, ds, rel); mism += 1; continue
        if r["split"] != s:
            print("split mismatch", s, r["split"], rel); mism += 1
        if norm(r["normalized_transcript"]) != t:
            print("text mismatch", s, rel, "|", r["normalized_transcript"], "|", t); mism += 1
print("split_assignments vs label CSV mismatches:", mism)

train_vocab = {w for t in S["train"] for w in t.split()}
held = S["val"] | S["test"]
forbidden = {w for t in held for w in t.split()} - train_vocab
print("train vocab", len(train_vocab), "forbidden words", sorted(forbidden))
print("forbidden by split: val-only", sorted({w for t in S['val'] for w in t.split()} - train_vocab),
      "test-only", sorted({w for t in S['test'] for w in t.split()} - train_vocab))

# ---- (a) pools
pools = {p: json.load(open(f"{D}/pool_{p}.json")) for p in "AB"}
for p, lst in pools.items():
    ns = [e["norm"] for e in lst]
    assert all(norm(e["text"]) == e["norm"] for e in lst)
    for ho in ("val", "test"):
        ex = sum(n in S[ho] for n in ns)
        dmin = [min(lev(n.split(), h.split()) for h in S[ho]) for n in ns]
        print(f"pool {p} vs {ho}: exact {ex}, ED<=1 {sum(d <= 1 for d in dmin)}, ED<=2 {sum(d <= 2 for d in dmin)}, "
              f"min-ED hist {sorted(collections.Counter(dmin).items())}, mean {statistics.mean(dmin):.3f}, median {statistics.median(dmin)}")
        for n, d in zip(ns, dmin):
            if d <= 1:
                print("   NEAR:", p, ho, n)
    fw = [n for n in ns if forbidden & set(n.split())]
    print(f"pool {p}: forbidden-word sentences {len(fw)}", fw[:5])
    print(f"pool {p}: exact train {sum(n in S['train'] for n in ns)}, OOV-vs-train sents {sum(bool(set(n.split()) - train_vocab) for n in ns)}")

# real-train sentences' min ED to test (excluding exact self since disjoint)
for ho in ("test", "val"):
    dtr = [min(lev(t.split(), h.split()) for h in S[ho]) for t in sorted(S["train"])]
    print(f"REAL TRAIN (unique {len(dtr)}) vs {ho}: min-ED hist {sorted(collections.Counter(dtr).items())}, mean {statistics.mean(dtr):.3f}, "
          f"median {statistics.median(dtr)}, ED<=1 {sum(d<=1 for d in dtr)} ({sum(d<=1 for d in dtr)/len(dtr):.1%}), ED<=2 {sum(d<=2 for d in dtr)} ({sum(d<=2 for d in dtr)/len(dtr):.1%})")
    # length-normalised version
for ho in ("test",):
    for name, ns in (("poolA", [e["norm"] for e in pools["A"]]), ("poolB", [e["norm"] for e in pools["B"]]), ("train", sorted(S["train"]))):
        r = [min(lev(n.split(), h.split()) / max(len(n.split()), len(h.split())) for h in S[ho]) for n in ns]
        print(f"{name} vs {ho}: normalised min-ED mean {statistics.mean(r):.3f} median {statistics.median(r):.3f}; frac<=0.25 {sum(x<=0.25 for x in r)/len(r):.1%}; frac<=0.34 {sum(x<=0.34 for x in r)/len(r):.1%}")

# known-word test sentences coverage: how many test sentences have a pool-A sentence within ED 2
for name, ns in (("poolA", [e["norm"] for e in pools["A"]]), ("poolB", [e["norm"] for e in pools["B"]]), ("train", sorted(S["train"]))):
    cov = collections.Counter(min(lev(n.split(), h.split()) for n in ns) for h in sorted(S["test"]))
    print(f"each TEST sentence's nearest {name} sentence ED hist: {sorted(cov.items())}")

# ---- (a) synth_all.csv decoded + kept/durkept csvs
pool_norm = {e["norm"]: p for p, lst in pools.items() for e in lst}
for f in ("synth_all", "synth_kept_A", "synth_kept_B", "synth_durkept_A", "synth_durkept_B"):
    rr = rows(f"{D}/{f}.csv")
    ts = [norm(dec(r[3])) for r in rr]
    bad_ds = [r for r in rr if r[0] != "synth_higgs_b8" or not r[1].startswith("FT_AUG_B8_")]
    notpool = [t for t in ts if t not in pool_norm]
    ex = sum(t in held for t in ts)
    near = sum(min(lev(t.split(), h.split()) for h in held) <= 1 for t in ts)
    fw = sum(bool(forbidden & set(t.split())) for t in ts)
    pools_c = collections.Counter(pool_norm.get(t) for t in ts)
    print(f"{f}: rows {len(rr)}, non-FT_AUG rows {len(bad_ds)}, text not in pools {len(notpool)}, exact val/test {ex}, ED<=1 val/test {near}, forbidden {fw}, pools {dict(pools_c)}, dup rel_path {len(rr)-len({r[1] for r in rr})}")
    if f.endswith("_A") or f.endswith("_B"):
        want = f[-1]
        print(f"   pool label consistent: {all(pool_norm.get(t) == want for t in ts)}")
json.dump({"forbidden": sorted(forbidden), "S": {k: sorted(v) for k, v in S.items()}}, open(sys.argv[1], "w"))

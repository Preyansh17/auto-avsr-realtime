import csv, json, collections, statistics, sys
import sentencepiece as spm
OUT = "/scratch/pa2753/asr_aug/audit/synth_filter"
sp = spm.SentencePieceProcessor(model_file="/home/pa2753/auto-avsr-realtime/spm/spm_unigram_1023.model")
train_sents = [sp.decode([int(t) for t in l.split(",")[3].split()]) for l in open("/scratch/pa2753/avsr_realtime/labels/splitv1/merged/train_spm1023.csv").read().splitlines() if l.strip()]
V = {w for s in train_sents for w in s.split()}
TS = set(train_sents)
print("train vocab", len(V))
R = list(csv.DictReader(open(f"{OUT}/recomputed.csv")))
for r in R:
    for k in ("wer", "cer", "recall", "dur", "ratio", "sfrac"): r[k] = float(r[k])
    r["ins"] = int(r["ins"]); r["kept"] = r["kept"] == "True"; r["dur_kept"] = r["dur_kept"] == "True"
    tw, hw = r["norm"].split(), r["hyp"].split()
    r["hyp_in_vocab"] = sum(w in V for w in hw) / max(1, len(hw))
    iv = [w for w in tw if w in V]; oov = [w for w in tw if w not in V]
    hc = collections.Counter(hw)
    r["iv_recall"] = sum(min(1, hc[w]) for w in iv) / len(iv) if iv else None
    r["oov_recall"] = sum(min(1, hc[w]) for w in oov) / len(oov) if oov else None
    r["n_oov"] = len(oov)
    r["hyp_is_train_sent"] = r["hyp"] in TS

def show(rows, n, title):
    print(f"\n### {title} (showing {min(n, len(rows))} of {len(rows)})")
    for r in rows[:n]:
        print(f"  {r['pool']} cer={r['cer']:.2f} wer={r['wer']:.2f} ins={r['ins']} rec={r['recall']:.2f} dur={r['dur']:.2f} | T: {r['norm']} | H: {r['hyp']} | {r['rel_path'].split('/')[0][10:]}/{r['rel_path'].split('/')[-1]}")

for p in "AB":
    cs = [r for r in R if r["pool"] == p]
    k = [r for r in cs if r["kept"]]; jr = [r for r in cs if r["reject"] == "judge"]
    print(f"\n=== pool {p}: kept {len(k)}, judge-only rejects {len(jr)}")
    for lab, g in (("kept", k), ("judge-only rejected", jr)):
        print(f"  {lab}: mean CER {statistics.mean(r['cer'] for r in g):.3f}, mean WER {statistics.mean(r['wer'] for r in g):.3f}, "
              f"recall<0.5: {sum(r['recall'] < 0.5 for r in g)}, recall<0.67: {sum(r['recall'] < 0.67 for r in g)}, WER>=0.5: {sum(r['wer'] >= 0.5 for r in g)}, "
              f"exact match: {sum(r['wer'] == 0 for r in g)}, hyp all-in-train-vocab: {sum(r['hyp_in_vocab'] == 1 for r in g)}, hyp==a train sentence: {sum(r['hyp_is_train_sent'] for r in g)}")
    show(sorted(k, key=lambda r: -r["cer"]), 15, f"pool {p} kept, highest CER")
    show(sorted(k, key=lambda r: r["recall"]), 15, f"pool {p} kept, lowest word recall")

# pool B: does judge failure track vocabulary?
B = [r for r in R if r["pool"] == "B"]
allhyp = [w for r in B for w in r["hyp"].split()]
print("\npool B hyps: fraction of hyp tokens in train vocab", sum(w in V for w in allhyp) / len(allhyp))
oovtargets = [w for r in B for w in r["norm"].split() if w not in V]
print("pool B: OOV target tokens", len(oovtargets), "of which appear in hyp", sum(1 for r in B for w in r["norm"].split() if w not in V and w in r["hyp"].split()))
by = collections.defaultdict(list)
for r in B:
    by[min(r["n_oov"], 4)].append(r)
for n in sorted(by):
    g = by[n]
    print(f"  B with {n}{'+' if n == 4 else ''} OOV target words: n={len(g)} judge-reject rate {sum('judge' in r['reject'] for r in g) / len(g):.2f} mean CER {statistics.mean(r['cer'] for r in g):.2f}")
jrB = [r for r in B if r["reject"] == "judge"]
iv_ok = [r for r in jrB if r["iv_recall"] is not None and r["iv_recall"] == 1.0]
print(f"B judge-only rejects: {len(jrB)}; all in-vocab target words recognised: {len(iv_ok)}; in-vocab recall>=0.75: {sum(1 for r in jrB if r['iv_recall'] is not None and r['iv_recall'] >= 0.75)}; no in-vocab words: {sum(r['iv_recall'] is None for r in jrB)}")
show(sorted(iv_ok, key=lambda r: r["cer"]), 20, "B judge-rejected with every in-vocab word recognised")
# pool A judge rejects: are they the judge "correcting" to a train sentence?
A = [r for r in R if r["pool"] == "A"]
jrA = [r for r in A if r["reject"] == "judge"]
print(f"\nA judge-only rejects {len(jrA)}: hyp is an exact ASR-train sentence: {sum(r['hyp_is_train_sent'] for r in jrA)}; via ins only: {sum(r['wer'] <= 0.5761904761904759 and r['ins'] > 1.05 for r in jrA)}")
print(f"A kept: hyp is an exact ASR-train sentence (≠target): {sum(r['hyp_is_train_sent'] and r['wer'] > 0 for r in A if r['kept'])}")
show(sorted(jrA, key=lambda r: r["wer"]), 15, "A judge rejects, lowest WER")
# per-reference / per pool judge-reject
print()
for ref in sorted({r["ref"] for r in R}):
    for p in "AB":
        g = [r for r in R if r["ref"] == ref and r["pool"] == p]
        print(f"  {ref} {p}: n={len(g)} kept {sum(r['kept'] for r in g)} judge {sum('judge' in r['reject'] for r in g)} dur {sum('dur' in r['reject'] for r in g)}")
# ref-text regurgitation / 'but'
refs = json.load(open("/scratch/pa2753/higgs_ft/refs/refs_ft.json")); refs = refs.get("refs") or refs
reft = {f"FT_AUG_B8_{k}": " ".join(v["transcript"].lower().split()) for k, v in refs.items() if k in ("ft_stitch5", "stitch5", "lowpitch5", "median1")}
def ngrams(ws, n): return {tuple(ws[i:i + n]) for i in range(len(ws) - n + 1)}
reg = []
for r in R:
    rt = reft[r["ref"]].split(); hw = r["hyp"].split(); tw = r["norm"].split()
    g = ngrams(hw, 4) & ngrams(rt, 4) - ngrams(tw, 4)
    if g: reg.append((r, g))
print(f"\nhyps sharing a 4-gram with their reference transcript not in target: {len(reg)}; kept among them: {sum(r['kept'] for r, _ in reg)}")
for r, g in reg[:10]:
    print("   ", r["kept"], r["reject"], "|T:", r["norm"], "|H:", r["hyp"], "|", r["ref"], list(g)[:2])
print("hyps containing 'but':", [(r["norm"], r["hyp"], r["ref"], r["kept"]) for r in R if "but" in r["hyp"].split()])
# short / dur rejects
print("\nshortest clips:", [(r["dur"], r["norm"], r["reject"]) for r in sorted(R, key=lambda r: r["dur"])[:8]])
print("dur rejects ratio>2:", sum(r["ratio"] > 2 for r in R), "ratio<0.5:", sum(r["ratio"] < 0.5 for r in R))
print("kept ratio range", min(r["ratio"] for r in R if r["kept"]), max(r["ratio"] for r in R if r["kept"]))
print("kept with ratio>1.6:", sum(r["ratio"] > 1.6 for r in R if r["kept"]), " ratio<0.6:", sum(r["ratio"] < 0.6 for r in R if r["kept"]))
json.dump([{k: r[k] for k in ("rel_path", "pool", "norm", "hyp", "cer", "wer", "recall", "kept", "reject")} for r in R], open(f"{OUT}/quality.json", "w"))

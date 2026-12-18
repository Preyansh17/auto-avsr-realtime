import sys, csv, json, numpy as np
sys.path.insert(0, "/scratch/pa2753/asr_aug/code"); sys.path.insert(0, "/home/pa2753/auto-avsr-realtime")
import filter_synth as F
D="/scratch/pa2753/asr_aug/data"
real=F.judge_scores(f"{D}/judge_real_val.tsv")
print("n real", len(real))
for k in ("wer","ins","cer"):
    v=sorted(x[k] for x in real.values()); print(k, "top5", [round(a,3) for a in v[-5:]], "p95", np.percentile(v,95))
thr={k: float(np.percentile([v[k] for v in real.values()],95)) for k in ("wer","ins","cer")}
print("passA", np.mean([v["wer"]<=thr["wer"] and v["ins"]<=thr["ins"] for v in real.values()]),
      "passWER", np.mean([v["wer"]<=thr["wer"] for v in real.values()]), "passCER", np.mean([v["cer"]<=thr["cer"] for v in real.values()]))
clips=list(csv.DictReader(open(f"{D}/filter_clips.csv")))
syn=F.judge_scores(f"{D}/judge_synth.tsv")
ROOT=F.ROOT; SD=F.SYNTH_DS
def count(tw,ti,tc):
    out={}
    for p in "AB":
        n=0
        for c in clips:
            if c["pool"]!=p or c["dur_kept"]!="True": continue
            j=syn[f"{ROOT}/{SD}/{c['rel_path']}"]
            bad=(j["wer"]>tw or j["ins"]>ti) if p=="A" else j["cer"]>tc
            n+= not bad
        out[p]=n
    return out
print("reported kept", {p: sum(c["kept"]=="True" for c in clips if c["pool"]==p) for p in "AB"})
print("used", count(thr["wer"],thr["ins"],thr["cer"]))
sv={k: sorted(x[k] for x in real.values()) for k in ("wer","ins","cer")}
print("3rd largest", count(sv["wer"][-3],sv["ins"][-3],sv["cer"][-3]))
print("2nd largest", count(sv["wer"][-2],sv["ins"][-2],sv["cer"][-2]))
print("4th largest", count(sv["wer"][-4],sv["ins"][-4],sv["cer"][-4]))
print("CER only B sweep", [(round(t,3), count(9,9,t)["B"]) for t in sv["cer"][-6:]])
# test-derived
tst=F.judge_scores("/scratch/pa2753/asr_aug/runs/whisper_R_seed1/test_hyps.tsv")
tt={k: float(np.percentile([v[k] for v in tst.values()],95)) for k in ("wer","ins","cer")}
print("n test", len(tst), "test p95", tt, "kept", count(tt["wer"],tt["ins"],tt["cer"]))
print("mean per-clip wer val", np.mean([v["wer"] for v in real.values()]), "test", np.mean([v["wer"] for v in tst.values()]))
print("mean cer val", np.mean([v["cer"] for v in real.values()]), "test", np.mean([v["cer"] for v in tst.values()]))

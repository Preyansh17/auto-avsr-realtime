import csv, os, statistics, json
import jiwer, re, string
_P = re.compile(f"[{re.escape(string.punctuation)}]")
def n(t): return " ".join(_P.sub(" ", t.lower()).split())
B = "/scratch/pa2753/asr_aug/runs"
def wer(p):
    rr = list(csv.DictReader(open(p), delimiter="\t"))
    return jiwer.wer([n(r["ref"]) for r in rr], [n(r["hyp"]) for r in rr])
res = {}
for model in ("whisper", "nemotron"):
    for arm in ("R", "S", "M0.5", "M1", "M2", "M4", "A0.5", "B0.5", "D0.5"):
        v, t = [], []
        for s in (1, 2, 3):
            d = f"{B}/{model}_{arm}_seed{s}"
            if os.path.exists(f"{d}/val_hyps.tsv"): v.append(wer(f"{d}/val_hyps.tsv"))
            if os.path.exists(f"{d}/test_hyps.tsv"): t.append(wer(f"{d}/test_hyps.tsv"))
        if v or t:
            res[(model, arm)] = (v, t)
            print(f"{model:8s} {arm:5s} val {[round(x*100,2) for x in v]} mean {statistics.mean(v)*100 if v else float('nan'):.2f} | test {[round(x*100,2) for x in t]} mean {statistics.mean(t)*100 if t else float('nan'):.2f}")
for model in ("whisper", "nemotron"):
    if (model, "R") not in res: continue
    rv, rt = res[(model, "R")]
    for arm, (v, t) in res.items():
        if arm[0] != model or arm[1] == "R" or not v or not t or not rv: continue
        dv = statistics.mean(v) - statistics.mean(rv); dt = statistics.mean(t) - statistics.mean(rt)
        print(f"{model} {arm[1]:5s} delta vs R: val {dv*100:+.2f}  test {dt*100:+.2f}  (val - test {100*(dv-dt):+.2f})")

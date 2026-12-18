import re, glob, os, ast
files = sorted(glob.glob("/scratch/pa2753/asr_aug/logs/aug_w_*_s[123]_*.out")) + [
    "/scratch/pa2753/auto-avsr/output/whisper_wdwarmup_14216354.out",
    "/scratch/pa2753/auto-avsr/output/whisper_wdwarmup_14230611.out",
    "/scratch/pa2753/auto-avsr/output/whisper_wdwarmup_14230612.out",
    "/scratch/pa2753/auto-avsr/output/whisper_epochsweep_14239386.out",
    "/scratch/pa2753/auto-avsr/output/whisper_epochsweep_14239387.out"]
for f in files:
    t = open(f, errors="ignore").read()
    host = re.search(r"(?:host=|on )(g[a-z]\d+)", t)
    ntr = re.search(r"train=(\d+) val=(\d+)", t)
    ev = [ast.literal_eval(m) for m in re.findall(r"(\{'eval_loss'[^}]*\})", t)]
    ev = [e for e in ev if "epoch" in e]
    if not ev:
        print(os.path.basename(f), "no evals"); continue
    w = [e["eval_wer"] for e in ev]
    b = min(range(len(w)), key=lambda i: (w[i], i))
    steps = re.findall(r"(\d+)/(\d+) \[", t)
    tot = max(int(s[1]) for s in steps) if steps else -1
    tm = re.findall(r"WER=([\d.]+)", t)
    resume = "RESUME" if re.search(r"[Rr]esum", t) else ""
    print("%-38s host=%s train=%s tot_steps~%d n_eval=%d best_ep=%s best_val=%.2f median_val=%.2f last5=%.2f test=%s %s" % (
        os.path.basename(f), host.group(1) if host else None, ntr.group(1), tot, len(w), ev[b]["epoch"], 100*w[b],
        100*sorted(w)[len(w)//2], 100*sum(w[-5:])/5, tm[-1] if tm else None, resume))

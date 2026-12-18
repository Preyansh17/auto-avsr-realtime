"""Parse whisper aug training logs (seeds 1-3) + original R logs: train=N, epochs, NaN, eval WER trajectory, best, final."""
import ast
import glob
import os
import re

BASE = "/scratch/pa2753/asr_aug"
ARMS = ["S", "M0.5", "M1", "M2", "M4", "A0.5", "B0.5", "D0.5"]
logs = {}
for arm in ARMS:
    for s in (1, 2, 3):
        g = sorted(glob.glob(f"{BASE}/logs/aug_w_{arm}_s{s}_*.out"))
        logs[f"{arm} s{s}"] = g
ORIG = {"R s1": "/scratch/pa2753/auto-avsr/output/whisper_wdwarmup_14216354.out",
        "R s2": "/scratch/pa2753/auto-avsr/output/whisper_wdwarmup_14230611.out",
        "R s3": "/scratch/pa2753/auto-avsr/output/whisper_wdwarmup_14230612.out"}
for k, v in ORIG.items():
    logs[k] = [v]

dictre = re.compile(r"\{'(?:loss|eval_loss|train_runtime)'[^{}]*\}")
for tag, files in logs.items():
    if len(files) != 1:
        print(tag, "LOG FILES:", files)
        if not files:
            continue
    t = open(files[-1], errors="replace").read()
    t2 = t.replace("\r", "\n")
    m = re.search(r"train=(\d+) val=(\d+)", t2)
    rows = None
    tc = f"{BASE}/runs/whisper_{tag.split()[0]}_seed{tag.split()[1][1:]}/train.csv"
    if os.path.exists(tc):
        rows = sum(1 for l in open(tc) if l.strip())
    evals, trains, final = [], [], None
    for d in dictre.findall(t2):
        try:
            x = ast.literal_eval(d.replace("nan", "float('nan')"))
        except Exception:
            x = eval(d.replace("nan", "float('nan')"))
        if "eval_wer" in x and "epoch" in x:
            evals.append(x)
        elif "loss" in x and "eval_wer" not in x:
            trains.append(x)
        elif "train_runtime" in x:
            final = x
    fv = re.search(r"Final val: (\{.*\})", t2)
    fvd = ast.literal_eval(fv.group(1)) if fv else None
    nans = sum(1 for x in trains if x["loss"] != x["loss"]) + len(re.findall(r"'loss': nan|grad_norm': nan|'grad_norm': inf", t2))
    wers = [e["eval_wer"] for e in evals]
    ep = [e["epoch"] for e in evals]
    best_i = min(range(len(wers)), key=lambda i: (wers[i], i)) if wers else None
    tbs = len(re.findall(r"^Traceback", t2, re.M))
    nwer = re.findall(r"N=(\d+)\s+WER=([\d.]+)\s+CER=([\d.]+)\s+words=(\d+)", t2)
    spec = re.search(r"SpecAugment: .*", t2)
    maxstep = re.findall(r"(\d+)/(\d+) \[", t2)
    total = maxstep[-1][1] if maxstep else None
    errs = sorted(set(re.findall(r"^(\w*Error[^\n]{0,120})", t2, re.M)))
    print(f"{tag}: train={m.group(1) if m else None} val={m.group(2) if m else None} csvrows={rows} evals={len(evals)} "
          f"last_epoch={ep[-1] if ep else None} total_steps={total} nan={nans} tracebacks={tbs} "
          f"best_epoch={ep[best_i] if wers else None} best_val_wer={min(wers) if wers else None:.4f} "
          f"final_val_wer={fvd.get('eval_wer') if fvd else None} final==min:{fvd and abs(fvd['eval_wer']-min(wers))<1e-12} "
          f"ties_at_min={sum(1 for w in wers if abs(w-min(wers))<1e-12)} train_loss_last={trains[-1]['loss'] if trains else None} "
          f"train_runtime={final.get('train_runtime') if final else None} decode={nwer}")
    print("     ", spec.group(0) if spec else "NO SPECAUG LINE", "| errors:", errs[:4])
    print("      val_wer traj:", " ".join(f"{w:.3f}" for w in wers))

"""Check hyps TSVs: same 40 utts + identical refs across arms; WER per run; R re-decode vs original."""
import csv
import os
import sys

sys.path.insert(0, "/home/pa2753/auto-avsr-realtime")
from asr_baselines.metrics import compute_wer_cer, normalize  # noqa: E402

BASE = "/scratch/pa2753/asr_aug"
ARMS = ["R", "S", "M0.5", "M1", "M2", "M4", "A0.5", "B0.5", "D0.5"]
L = "/scratch/pa2753/avsr_realtime/labels/splitv1/merged"


def load(p):
    with open(p, encoding="utf-8") as f:
        rd = csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        return [(r["path"], r["ref"], r["hyp"]) for r in rd]


def labels(split):
    out = []
    for l in open(f"{L}/{split}_spm1023.csv").read().splitlines():
        if l.strip():
            p = l.split(",")
            out.append(p[1])
    return out


for split in ("val", "test"):
    lab = labels(split)
    lab_b = [os.path.basename(x) for x in lab]
    print(f"== {split}: label rows {len(lab)}, unique basenames {len(set(lab_b))}")
    ref0 = None
    for arm in ARMS:
        for s in (1, 2, 3):
            p = f"{BASE}/runs/whisper_{arm}_seed{s}/{split}_hyps.tsv"
            if not os.path.exists(p):
                print(f"  {arm} s{s}: MISSING {p}")
                continue
            rows = load(p)
            keys = [os.path.basename(r[0]) for r in rows]
            refs = {os.path.basename(r[0]): r[1] for r in rows}
            if ref0 is None:
                ref0 = refs
                ref0_tag = f"{arm} s{s}"
            same_keys = set(refs) == set(ref0)
            same_refs = same_keys and all(refs[k] == ref0[k] for k in refs)
            order_ok = [os.path.basename(x) for x in lab] == [k.replace('.wav', '.mp4') if False else k for k in keys]
            m = compute_wer_cer([r[1] for r in rows], [r[2] for r in rows])
            empty = sum(1 for r in rows if not normalize(r[2]))
            prefixes = sorted({os.path.dirname(os.path.dirname(os.path.dirname(r[0]))) for r in rows})
            print(f"  {arm} s{s}: n={len(rows)} uniq={len(set(keys))} same_keys_as_{ref0_tag}={same_keys} refs_identical={same_refs} "
                  f"label_order={order_ok} WER={100*m['wer']:.2f} words={m['n_words']} empty_hyps={empty} prefix={prefixes[:2]}")

# R re-decode vs original training-job decode (whisper_splitv1/wdwarmup sbatch wrote the TEST decode to val_hyps.tsv)
print("== R re-decode vs original")
for s in (1, 2, 3):
    orig = f"/scratch/pa2753/experiments/whisper_asr/whisper_largev3_specaug_splitv1_merged_wdwarmup_seed{s}/val_hyps.tsv"
    new = f"{BASE}/runs/whisper_R_seed{s}/test_hyps.tsv"
    if not os.path.exists(orig):
        print(f"  s{s}: no original {orig}; dir: {sorted(os.listdir(os.path.dirname(orig)))}")
        continue
    a, b = load(orig), load(new)
    da = {os.path.basename(r[0]): (r[1], r[2]) for r in a}
    db = {os.path.basename(r[0]): (r[1], r[2]) for r in b}
    diff_h = [k for k in da if k in db and da[k][1] != db[k][1]]
    diff_r = [k for k in da if k in db and da[k][0] != db[k][0]]
    ma = compute_wer_cer([r[1] for r in a], [r[2] for r in a])
    mb = compute_wer_cer([r[1] for r in b], [r[2] for r in b])
    print(f"  s{s}: orig n={len(a)} WER={100*ma['wer']:.2f} | redecode n={len(b)} WER={100*mb['wer']:.2f} | keys equal={set(da)==set(db)} "
          f"hyp diffs={len(diff_h)} ref diffs={len(diff_r)}")
    for k in diff_h[:5]:
        print("     ", k, "|", da[k][1], "||", db[k][1])

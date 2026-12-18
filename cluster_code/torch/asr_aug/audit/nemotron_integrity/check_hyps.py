import csv, os, sys, statistics
sys.path.insert(0, "/home/pa2753/auto-avsr-realtime")
sys.path.insert(0, "/scratch/pa2753/asr_aug/code")
from asr_baselines.metrics import normalize, compute_wer_cer  # noqa: E402
from report import load, wer  # noqa: E402

B = "/scratch/pa2753/asr_aug/runs"
res = {}
for arm in ("R", "M0.5", "S"):
    for s in (1, 2, 3):
        p = f"{B}/nemotron_{arm}_seed{s}/test_hyps.tsv"
        raw = list(csv.DictReader(open(p), delimiter="\t"))
        d = load(p)
        res[(arm, s)] = (raw, d)
        cw = compute_wer_cer([r["ref"] for r in raw], [r["hyp"] for r in raw])["wer"]
        print(f"{arm} s{s}: rows={len(raw)} unique_basenames={len(d)} report_wer={100*wer(d.values()):.2f} "
              f"metrics.compute_wer={100*cw:.2f} empty_hyps={sum(1 for r in raw if not r['hyp'].strip())} "
              f"realpath0={os.path.realpath(raw[0]['path'])}")
ref_raw, ref_d = res[("R", 1)]
for k, (raw, d) in res.items():
    same_keys = sorted(d) == sorted(ref_d)
    same_refs = all(d[u]["ref"] == ref_d[u]["ref"] for u in ref_d) if same_keys else False
    same_raw_refs = [r["ref"] for r in raw] == [r["ref"] for r in ref_raw]
    same_real = [os.path.realpath(r["path"]) for r in raw] == [os.path.realpath(r["path"]) for r in ref_raw]
    print(k, "same_basenames", same_keys, "same_norm_refs", same_refs, "same_raw_refs_in_order", same_raw_refs,
          "same_realpaths_in_order", same_real)
for arm in ("R", "M0.5", "S"):
    w = [100 * wer(res[(arm, s)][1].values()) for s in (1, 2, 3)]
    print(arm, "mean test WER", round(statistics.mean(w), 2), [round(x, 2) for x in w])
# do raw refs differ from normalized refs in any way across models (e.g. casing)
print("example raw ref R:", ref_raw[0]["ref"], "| M0.5:", res[("M0.5", 1)][0][0]["ref"])

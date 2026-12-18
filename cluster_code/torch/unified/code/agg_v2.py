import json, glob, statistics as st
R = "/scratch/pa2753/unified/ft/runs"
sets = ["test30", "oov50", "test_open38", "conv34", "val25", "val30"]
cfgs = ["offline", "L5.6_C0.56_R0.56", "L5.6_C0.16_R0.4", "L5.6_C0.08_R0.08", "cache70_1", "cache70_13"]
for arm in ["nemotron_en_v2r", "nemotron_en_v2h", "unified_v2r", "unified_v2h", "unified_v2o"]:
    for c in cfgs:
        L = [json.load(open(f)) for f in glob.glob(f"{R}/{arm}_seed?/teval/*_{c}_scores.json")]
        if not L: continue
        m = " ".join(f"{k}={st.mean(d[k]['wer'] for d in L):.2f}" for k in sets)
        sd = f"{st.stdev(d['conv34']['wer'] for d in L):.2f}" if len(L) > 1 else "-"
        rng = f"{min(d['test_open38']['wer'] for d in L):.1f}-{max(d['test_open38']['wer'] for d in L):.1f}"
        print(f"{arm:16s} {c:17s} n={len(L)} {m} | conv sd={sd} open rng={rng}")

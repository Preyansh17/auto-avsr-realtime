"""Audit part 3: generation metadata, refs, extreme audio, loader."""
import csv, glob, json, collections, sys
import numpy as np, soundfile as sf
sys.path.insert(0, "/home/pa2753/auto-avsr-realtime")
GEN = "/scratch/pa2753/gen_runs"
D = "/scratch/pa2753/asr_aug/data"
meta = [r for m in sorted(glob.glob(f"{GEN}/FT_AUG_B8_*/synthetic/metadata/*.csv")) for r in csv.DictReader(open(m))]
print("rows", len(meta), "unique prompt_id", len({r['prompt_id'] for r in meta}), "unique utt_id", len({r['utt_id'] for r in meta}),
      "unique seed", len({r['seed'] for r in meta}), "unique audio", len({r['audio_path'] for r in meta}))
print("by variant", collections.Counter(r["variant"] for r in meta))
print("ref audio per variant", {v: sorted({r['reference_audio_path'] for r in meta if r['variant'] == v}) for v in {r['variant'] for r in meta}})
print("model paths", collections.Counter(r["higgs_model_path"] for r in meta))
print("sample rates", collections.Counter(r["sample_rate"] for r in meta), "split", collections.Counter(r["synthetic_split"] for r in meta))
rms = np.array([float(r["rms"]) for r in meta]); pk = np.array([float(r["abs_peak"]) for r in meta])
print("rms min/p1/median", rms.min(), np.percentile(rms, 1), np.median(rms), "peak>=0.999:", (pk >= 0.999).sum(), "peak<0.05:", (pk < 0.05).sum())
d = np.array([float(r["duration_sec"]) for r in meta])
print("dur <1s:", (d < 1).sum(), "<0.5s:", (d < 0.5).sum(), "dur max", d.max())
print("transcript vs norm mismatch (lower/strip punct):", sum(r["transcript"].lower() != r["norm_transcript"] for r in meta))
# plan
plan = json.load(open(f"{D}/plan_gen.json"))
print("plan keys", list(plan), "model_path", plan["model_path"], "units", len(plan["units"]))
u0 = plan["units"][0]; print("unit keys", list(u0), {k: (v if not isinstance(v, list) else f"list[{len(v)}]") for k, v in u0.items()})
print("first prompt", u0["prompts"][0] if u0.get("prompts") else None)
seeds = collections.Counter(str(u.get("seed")) for u in plan["units"]); print("unit seeds", seeds)
adapters = collections.Counter(str(u.get("adapter") or u.get("adapter_path") or u.get("lora")) for u in plan["units"]); print("adapters", adapters)
# filter_clips kept with extreme peaks
fc = {r["rel_path"]: r for r in csv.DictReader(open(f"{D}/filter_clips.csv"))}
import os
for r in meta:
    rel = os.path.relpath(r["audio_path"], GEN)
    if float(r["abs_peak"]) >= 0.999 or float(r["abs_peak"]) < 0.05:
        c = fc[rel]; print("  extreme peak", r["abs_peak"], r["duration_sec"], c["kept"], c["reject"], c["norm"], "||", c["judge_hyp"])
# empty judge hyps
print("empty judge hyp:", sum(1 for c in fc.values() if not c["judge_hyp"].strip()))
# refs
refs = json.load(open("/scratch/pa2753/higgs_ft/refs/refs_ft.json"))
print("refs type", type(refs).__name__, list(refs)[:10] if isinstance(refs, dict) else len(refs))

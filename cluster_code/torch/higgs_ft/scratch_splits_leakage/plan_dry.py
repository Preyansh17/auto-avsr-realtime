import sys, json, csv, collections
sys.path.insert(0, "/scratch/pa2753/higgs_ft")
import build_plan_ft as B
S = "/scratch/pa2753/higgs_ft/scratch_splits_leakage"
B.GEN = S + "/gen_dry"
for split in ("tts_val", "tts_test"):
    sys.argv = ["x", "--out", f"{S}/plan_{split}.json", "--split", split, "--ref", "ft_stitch5",
                "--ref-json", S + "/refs_rerun/refs_ft.json", "--seeds", "1", "2", "3", "--adapter", "none=none"]
    B.main()
    plan = json.load(open(f"{S}/plan_{split}.json"))
    nb = collections.defaultdict(list)
    for u in plan["units"]:
        nb[u["variant"]] += [p["prompt_id"] for p in u["prompts"]]
    print(split, "units", len(plan["units"]), "prompts/variant (n, unique)", {k: (len(v), len(set(v))) for k, v in nb.items()},
          "seed_bases", sorted({u["seed_base"] for u in plan["units"]}))
    held = json.load(open(S + "/heldout_pids.json"))["test" if split == "tts_test" else "val"]
    allp = {p for v in nb.values() for p in v}
    print("  prompt ids == held-out pids:", allp == set(held))
    rm = list(csv.DictReader(open(f"{S}/gen_dry/FT_none_ft_stitch5_{split}_s1/manifests/real_manifest.csv")))
    print("  real_manifest rows", len(rm), "unique norms", len({r["norm_transcript"] for r in rm}))

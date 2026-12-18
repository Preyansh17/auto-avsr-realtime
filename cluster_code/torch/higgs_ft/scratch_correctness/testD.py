import os, sys, json, csv, glob, subprocess, hashlib, collections
CODE = "/scratch/pa2753/higgs_ft/scratch_correctness/code"
SCR = "/scratch/pa2753/higgs_ft/scratch_correctness"
sys.path.insert(0, CODE)
import build_plan_ft as B
B.GEN = f"{SCR}/gen_runs"          # never touch the real gen_runs
os.makedirs(B.GEN, exist_ok=True)
sp = json.load(open("/scratch/pa2753/higgs_ft/data/splits.json"))
# fake refs file (the real refs_ft.json may not exist yet) with the schema prep_data.do_refs writes
refs = {"refs": {"ft_stitch5": {"audio_path": "/scratch/pa2753/higgs_ft/refs/ft_stitch5.wav", "transcript": "a b c",
                                "source_utt_ids": ["x"], "source_audio_paths": ["/p1.wav", "/p2.wav"], "duration_sec": 20.0}}}
json.dump(refs, open(f"{SCR}/refs_fake.json", "w"))

def run(split, seeds, extra=()):
    out = f"{SCR}/plan_{split}.json"
    sys.argv = ["build_plan_ft.py", "--out", out, "--split", split, "--ref", "ft_stitch5", "--ref-json", f"{SCR}/refs_fake.json",
                "--seeds", *map(str, seeds), "--adapter", "A_r16_e05=/scratch/pa2753/higgs_ft/runs/A_r16/epoch_05", "--adapter", "none=none", *extra]
    B.main()
    return json.load(open(out))

for split in ("tts_val", "tts_test"):
    plan = run(split, [1, 2, 3])
    units = plan["units"]
    print(split, "units", len(units), "prompts/unit", collections.Counter(len(u["prompts"]) for u in units),
          "adapters", collections.Counter(u["adapter"].split("/")[-2:][-1] if u["adapter"] != "none" else "none" for u in units),
          "seed_bases", sorted({u["seed_base"] for u in units}))
    pids = [p["prompt_id"] for p in units[0]["prompts"]] + [p["prompt_id"] for p in units[1]["prompts"]] if len(units) > 1 else []
    # per (adapter, seed) variant: prompts cover each split sentence exactly once
    byv = collections.defaultdict(list)
    for u in units:
        byv[u["variant"]].extend(p["prompt_id"] for p in u["prompts"])
    nsent = len({sp["clips"][u]["norm"] for u in sp[split]})
    print("  variants", len(byv), "| sentences in split", nsent, "| each variant prompts", sorted({len(v) for v in byv.values()}), "unique", sorted({len(set(v)) for v in byv.values()}))
    # real manifest rows
    rm = f"{B.GEN}/{units[0]['variant']}/manifests/real_manifest.csv"
    print("  real rows", sum(1 for _ in csv.DictReader(open(rm))), "| split clips", len(sp[split]))
    # prompt ids paired with the baseline run
    base_meta = glob.glob("/scratch/pa2753/gen_runs/R1_stitch5_s1/synthetic/metadata/*.csv")
    rows = {}
    for f in base_meta:
        for r in csv.DictReader(open(f)):
            rows[r["prompt_id"]] = r
    mine = set(byv[units[0]["variant"]])
    print("  prompt ids found in baseline R1_stitch5_s1 metadata:", len(mine & set(rows)), "/", len(mine))
    # seed formula parity with baseline rows (s1 unit)
    u1 = next(u for u in units if u["variant"].endswith("_s1"))
    ok = bad = 0
    for p in u1["prompts"]:
        if p["prompt_id"] in rows:
            seed = int(u1["seed_base"]) + int(B.stable_id(p["prompt_id"], length=8), 16) % 1000000
            if str(seed) == rows[p["prompt_id"]]["seed"]:
                ok += 1
            else:
                bad += 1
    print("  seed parity with R1_stitch5_s1 metadata: match", ok, "mismatch", bad)
    # text parity (display_text) between plan prompt text and baseline transcript
    from gen_higgs import display_text, normalize_text
    tm = sum(1 for p in u1["prompts"] if p["prompt_id"] in rows and display_text(p["text"]) == rows[p["prompt_id"]]["transcript"])
    print("  text parity vs baseline transcript:", tm, "/", len(u1["prompts"]))
    # params parity with baseline plan
    bp = json.load(open("/scratch/pa2753/gen_runs/plan.json"))["units"][0]
    print("  params equal baseline:", u1["params"] == bp["params"], "| system equal:", u1["system_prompt"] == bp["system_prompt"], "| model_path", plan["model_path"])
    print("  unit keys diff vs baseline:", sorted(set(u1) ^ set(bp)))
    # references.csv header equals baseline
    h1 = open(f"{B.GEN}/{u1['variant']}/manifests/references.csv").readline()
    h0 = open("/scratch/pa2753/gen_runs/R1_stitch5_s1/manifests/references.csv").readline()
    print("  references.csv header equal baseline:", h1 == h0)

# seed formula in build_plan.py: seed_base = SEED1 + 0/1/2 for s1/s2/s3
print("seed bases (s1,s2,s3) expected", [260619825, 260619826, 260619827])

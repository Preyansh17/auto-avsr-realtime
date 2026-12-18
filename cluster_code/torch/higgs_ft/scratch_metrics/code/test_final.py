"""Scratch test driver for final_eval (not shipped). Stage 1: select.json + fake adapter -> `plan`. Stage 2: fake gen ->
`items`. Stage 3: stand-in PathBench scores (FABRICATED where no existing score) + stand-in v2 dirs -> `table`."""
import csv, glob, json, os, random, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ft_metrics as M
import final_eval as fe

stage = sys.argv[1]
S = os.environ["HIGGS_FT_ROOT"]
GENR = os.environ["HIGGS_FT_GEN"]
OUTV2 = os.environ["TTS_EVAL_OUT_V2"]
splits = M.load_splits()
targets = M.split_targets(splits, "tts_test")

if stage == "prepare":
    os.makedirs(f"{S}/runs/B_t/epoch_05", exist_ok=True)
    open(f"{S}/runs/B_t/epoch_05/adapter_config.json", "w").write("{}")
    json.dump({"run": "B_t", "chosen": 5, "select_ref": "ft_stitch5", "split_hash": splits["log"]["split_hash"]},
              open(f"{S}/runs/B_t/select.json", "w"))
    print("prepared")

if stage == "fakegen":
    fp = json.load(open(f"{fe.FINAL}/final_plan.json"))
    names = fp["runs"]["B_t"]["run_names"]
    for s, rn in zip(fp["seeds"], names):
        src, _ = M.load_synth(f"R1_stitch5_s{s}", GENR)
        d = f"{GENR}/{rn}/synthetic/metadata"
        os.makedirs(d, exist_ok=True)
        rows = [src[n] for n in targets]
        with open(f"{d}/{rn}__c0.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        v2 = fp["runs"]["B_t"]["v2_dirs"][s - 1]
        if os.path.lexists(v2):
            os.remove(v2)
        os.symlink(f"/scratch/pa2753/tts_eval/out_v2/gen_R1_stitch5_s{s}", v2)
    print("fake gen + v2 stand-ins written")

if stage == "fakepb":
    # existing scores by audio_path; fabricated (clearly) for the rest
    ex = {}
    for f in glob.glob("/scratch/pa2753/pb_eval/out/*/items_scored.csv"):
        for r in csv.DictReader(open(f)):
            ex.setdefault(r["audio_path"], r)
    items = list(csv.DictReader(open(f"{fe.FINAL}/pb_items_all.csv")))
    by_text = {}
    for it in items:
        r = ex.get(it["audio_path"])
        if r:
            by_text.setdefault((it["severity"].split("_s")[0], M.norm(it["transcript"])), r)
    rng = random.Random(0)
    out, fab = [], 0
    for it in items:
        r = ex.get(it["audio_path"])
        if r is None:
            fab += 1
            # fabricate from any scored row of the same sentence, jittered
            base = next((v for (g, n), v in by_text.items() if n == M.norm(it["transcript"])), None)
            r = dict(base) if base else {}
            for m in ("per", "artp", "dartp", "dper"):
                try:
                    r[m] = float(r[m]) * (1 + rng.uniform(-0.1, 0.1))
                except (KeyError, ValueError, TypeError):
                    r[m] = ""
        row = dict(it)
        row.update({m: r.get(m, "") for m in M.PB_METRICS})
        out.append(row)
    for i in range(2):
        os.makedirs(f"{fe.FINAL}/pb_out/chunk_{i:02d}", exist_ok=True)
        M.write_csv(f"{fe.FINAL}/pb_out/chunk_{i:02d}/items_scored.csv", out[i::2], M.ITEM_FIELDS + list(M.PB_METRICS))
    print(f"stand-in PB: {len(out)} items, {fab} fabricated (NOT real scores)")

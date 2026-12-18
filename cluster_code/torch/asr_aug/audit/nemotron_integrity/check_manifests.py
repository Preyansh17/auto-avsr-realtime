import json, os, collections
import soundfile as sf

RUNS = "/scratch/pa2753/asr_aug/runs"
DATA = "/scratch/pa2753/asr_aug/data"
RREF = "/scratch/pa2753/experiments/nemotron_asr/nemotron_fullft_epochs210_splitv1merged_seed{}_speedperturb"


def load(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def rows(p):
    return [l for l in open(p).read().splitlines() if l.strip()]


def key(e):
    return os.path.realpath(e["audio_filepath"])


durcache = {}


def realdur(p):
    if p not in durcache:
        i = sf.info(p)
        durcache[p] = i.frames / i.samplerate
    return durcache[p]


R = {s: {k: load(f"{RREF.format(s)}/{k}_manifest.jsonl") for k in ("train", "val", "test")} for s in (1, 2, 3)}
rtrain = {key(e): (round(e["duration"], 3), e["text"]) for e in R[1]["train"]}
print("R train n", len(R[1]["train"]), "R seeds identical train/val/test:",
      all(R[s][k] == R[1][k] for s in (2, 3) for k in ("train", "val", "test")))
poolA, poolB = set(rows(f"{DATA}/synth_kept_A.csv")), set(rows(f"{DATA}/synth_kept_B.csv"))
print("kept pools", len(poolA), len(poolB))
for arm in ("M0.5", "S"):
    for s in (1, 2, 3):
        d = f"{RUNS}/nemotron_{arm}_seed{s}"
        tr = load(f"{d}/train_manifest.jsonl")
        csv = rows(f"{d}/train.csv")
        csv_syn = [r for r in csv if r.startswith("synth_higgs_b8")]
        nA = sum(r in poolA for r in csv_syn)
        nB = sum(r in poolB for r in csv_syn)
        syn = [e for e in tr if "/gen_runs/" in key(e)]
        real = [e for e in tr if "/gen_runs/" not in key(e)]
        missing = [e["audio_filepath"] for e in tr if not os.path.isfile(e["audio_filepath"])]
        baddur = [(e["audio_filepath"], e["duration"], realdur(e["audio_filepath"])) for e in tr
                  if os.path.isfile(e["audio_filepath"]) and abs(realdur(e["audio_filepath"]) - e["duration"]) > 0.01]
        oor = [(os.path.basename(e["audio_filepath"]), round(e["duration"], 2)) for e in tr
               if not (0.3 <= e["duration"] <= 20.0)]
        realset = {key(e): (round(e["duration"], 3), e["text"]) for e in real}
        dup = len(tr) - len({key(e) for e in tr})
        emptytext = sum(1 for e in tr if not e["text"].strip())
        sd = sorted(e["duration"] for e in syn) or [0]
        sr = sorted(realdur(key(e)) and sf.info(key(e)).samplerate for e in syn[:20])
        wpath = f"{RUNS}/whisper_{arm}_seed{s}/train.csv"
        wsame = (sorted(rows(wpath)) == sorted(csv)) if os.path.exists(wpath) else "n/a"
        print(f"{arm} s{s}: csv={len(csv)} (synA={nA} synB={nB} syn_not_in_kept={len(csv_syn)-nA-nB}) manifest={len(tr)} "
              f"real={len(real)} syn={len(syn)} missing={len(missing)} dur_mismatch={len(baddur)} "
              f"out_of_[0.3,20]s={oor[:5]}(n={len(oor)}) dup={dup} empty_text={emptytext} real==R_train:{realset == rtrain} "
              f"syn_dur min/med/max={sd[0]:.2f}/{sd[len(sd)//2]:.2f}/{sd[-1]:.2f} syn_sr={set(sr)} same_rows_as_whisper={wsame}")
        for k in ("val", "test"):
            m = load(f"{d}/{k}_manifest.jsonl")
            a = [(key(e), round(e["duration"], 4), e["text"]) for e in m]
            b = [(key(e), round(e["duration"], 4), e["text"]) for e in R[1][k]]
            print(f"   {k}: n={len(m)} synthetic={sum('/gen_runs/' in x[0] for x in a)} "
                  f"identical_to_R(realpath,dur,text,order)={a == b}")

"""Leakage audit part 2: audio-level leakage (c, d, e, f). Read-only."""
import collections, csv, glob, hashlib, json, os, re, sys
import sentencepiece as spm

L = "/scratch/pa2753/avsr_realtime/labels/splitv1/merged"
D = "/scratch/pa2753/asr_aug/data"
RUNS = "/scratch/pa2753/asr_aug/runs"
H = "/scratch/pa2753/higgs_ft"
G = "/scratch/pa2753/gen_runs"
sp = spm.SentencePieceProcessor(model_file="/home/pa2753/auto-avsr-realtime/spm/spm_unigram_1023.model")


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z' ]", " ", s.lower())).strip()


def stem(p):
    return os.path.splitext(os.path.basename(p))[0]


def rows(p):
    return [l.split(",") for l in open(p).read().splitlines() if l.strip()]


def dec(tok):
    return sp.decode([int(t) for t in tok.split()])


lab = {s: rows(f"{L}/{s}_spm1023.csv") for s in ("train", "val", "test")}
ST = {s: {stem(r[1]): r for r in v} for s, v in lab.items()}
TXT = {s: {norm(dec(r[3])) for r in v} for s, v in lab.items()}
for s in ST:
    assert len(ST[s]) == len(lab[s]), f"duplicate stems in {s}"
print("stem overlaps train&val", len(set(ST['train']) & set(ST['val'])), "train&test", len(set(ST['train']) & set(ST['test'])),
      "val&test", len(set(ST['val']) & set(ST['test'])))
# stem should encode the sentence too: check the filename sentence vs label text for test
for s in ("val", "test"):
    bad = 0
    for k, r in ST[s].items():
        fn = re.sub(r"^\d+_", "", k).split("_")[0]
        if norm(fn) != norm(dec(r[3])):
            bad += 1
    print(f"{s}: filename-sentence != label text for {bad} rows")

# ---------------- (c) Higgs TTS split
spl = json.load(open(f"{H}/data/splits.json"))
cfg = json.load(open(f"{H}/runs/B_r64/config.json"))
h = hashlib.sha1(json.dumps({k: sorted(spl[k]) for k in ("tts_train", "tts_val", "tts_test")}).encode()).hexdigest()[:12]
print(f"split hash recomputed {h}; splits.json log {spl['log']['split_hash']}; B_r64 config {cfg['split_hash']}; "
      f"n_train cfg {cfg['n_train_clips']} vs len(tts_train) {len(spl['tts_train'])}; n_val cfg {cfg['n_val_clips']} vs {len(spl['tts_val'])}")
clips = spl["clips"]
for part in ("tts_train", "tts_val", "tts_test"):
    us = spl[part]
    stems = {stem(clips[u]["audio_path"]): u for u in us}
    txt = {norm(clips[u]["transcript"]) for u in us}
    out = {}
    for s in ("train", "val", "test"):
        out[s] = (len(set(stems) & set(ST[s])), len(txt & TXT[s]))
    unk = [k for k in stems if not any(k in ST[s] for s in ST)]
    print(f"{part} ({len(us)} clips): stem/text matches vs ASR train {out['train']}, val {out['val']}, test {out['test']}; "
          f"not in any ASR split {len(unk)} {unk[:3]}")
# is every ASR clip accounted for? dropped ids = ASR test?
drop = spl["asr_dropped_utt_ids"]
print("asr_dropped_utt_ids", len(drop), "in clips dict:", len(set(drop) & set(clips)))
# all 354 clips: any test stem?
allstems = {stem(c["audio_path"]) for c in clips.values()}
print("clips dict stems vs ASR test stems:", len(allstems & set(ST["test"])), "; vs val:", len(allstems & set(ST["val"])))
val_in_train = sorted(stem(clips[u]["audio_path"]) for u in spl["tts_train"] if stem(clips[u]["audio_path"]) in ST["val"])
print("ASR val clips inside tts_train:", len(val_in_train))
for k in val_in_train:
    print("   ", k)
# codes dir: any code files for non-tts ids?
codes = {stem(p) for p in glob.glob(f"{H}/data/codes/*.pt")}
print("codes files", len(codes), "codes for dropped ASR-test utts:", len(codes & set(drop)))

# ---------------- (d) references
refs = json.load(open(f"{H}/refs/refs_ft.json"))["refs"]
base = json.load(open(f"{G}/_refs/refs.json"))
for k in ("ft_stitch5", "stitch5", "lowpitch5", "median1"):
    v = refs[k]
    srcs = v["source_audio_paths"]
    hit = {s: [stem(p) for p in srcs if stem(p) in ST[s]] for s in ("train", "val", "test")}
    other = [stem(p) for p in srcs if not any(stem(p) in ST[s] for s in ST)]
    bsrc = base.get(k, {}).get("source_audio_paths") if isinstance(base.get(k), dict) else None
    print(f"ref {k}: {len(srcs)} sources -> ASR train {len(hit['train'])}, val {hit['val']}, test {hit['test']}, other {other}; "
          f"base refs.json sources identical: {bsrc == srcs if bsrc is not None else 'n/a'}")
# plan units: ref wav + ref text actually used
plan = json.load(open(f"{D}/plan_gen.json"))
used = collections.Counter((u["ref_wav"], u["ref_text"][:60], u["adapter"]) for u in plan["units"])
for k, n in used.items():
    print("plan unit ref:", k, n)

# ---------------- (e) training files of every audited run
real_rows = set(map(tuple, lab["train"]))
kept = {k: set(map(tuple, rows(f"{D}/{k}.csv"))) for k in ("synth_kept_A", "synth_kept_B", "synth_durkept_A", "synth_durkept_B")}
arms = ["S", "M0.5", "M1", "M2", "M4", "A0.5", "B0.5", "D0.5"]
heldstems = set(ST["val"]) | set(ST["test"])
for a in arms:
    for s in (1, 2, 3):
        p = f"{RUNS}/whisper_{a}_seed{s}/train.csv"
        rr = [tuple(r) for r in rows(p)]
        realp = [r for r in rr if r[0] != "synth_higgs_b8"]
        syn = [r for r in rr if r[0] == "synth_higgs_b8"]
        tst = [r for r in rr if stem(r[1]) in ST["test"]]
        vl = [r for r in rr if stem(r[1]) in ST["val"]]
        txt_test = [r for r in rr if norm(dec(r[3])) in TXT["test"]]
        src = "synth_durkept" if a[0] == "D" else "synth_kept"
        allowed = set()
        if a[0] in "MSD":
            allowed = kept[f"{src}_A"] | kept[f"{src}_B"]
        elif a[0] in "AB":
            allowed = kept[f"synth_kept_{a[0]}"]
        print(f"whisper {a} s{s}: rows {len(rr)} real {len(realp)} (==train csv set: {set(realp) == real_rows if realp else 'none'}, dup {len(realp)-len(set(realp))}) "
              f"synth {len(syn)} (all in allowed kept csv: {set(syn) <= allowed}, dup {len(syn)-len(set(syn))}); test-stem rows {len(tst)}, val-stem rows {len(vl)}, test-text rows {len(txt_test)}")
for a in ("S", "M0.5"):
    for s in (1, 2, 3):
        d = f"{RUNS}/nemotron_{a}_seed{s}"
        m = [json.loads(l) for l in open(f"{d}/train_manifest.jsonl")]
        tc = [tuple(r) for r in rows(f"{d}/train.csv")]
        st_ = [stem(x["audio_filepath"]) for x in m]
        tstems = {stem(r[1]) for r in tc}
        tst = sum(k in ST["test"] for k in st_)
        vl = sum(k in ST["val"] for k in st_)
        tt = sum(norm(x["text"]) in TXT["test"] for x in m)
        real_ok = {r for r in tc if r[0] != "synth_higgs_b8"} == real_rows if a != "S" else not [r for r in tc if r[0] != "synth_higgs_b8"]
        # realpaths of manifest audio
        rp = collections.Counter(os.path.realpath(x["audio_filepath"]).split("/")[3] for x in m)
        print(f"nemotron {a} s{s}: manifest {len(m)} vs train.csv {len(tc)}; stems equal {set(st_) == tstems}; real rows==train csv {real_ok}; "
              f"test-stem {tst}, val-stem {vl}, test-text {tt}; realpath roots {dict(rp)}; text matches train.csv decode: "
              f"{sorted(norm(x['text']) for x in m) == sorted(norm(dec(r[3])) for r in tc)}")
        whis = f"{RUNS}/whisper_{a}_seed{s}/train.csv"
        print(f"    same synthetic subset as whisper {a} s{s}: {set(tc) == set(map(tuple, rows(whis)))}")
# Nemotron R originals
for s in (1, 2, 3):
    d = f"/scratch/pa2753/experiments/nemotron_asr/nemotron_fullft_epochs210_splitv1merged_seed{s}_speedperturb"
    m = [json.loads(l) for l in open(f"{d}/train_manifest.jsonl")]
    st_ = [stem(x["audio_filepath"]) for x in m]
    print(f"nemotron R s{s} original: manifest {len(m)}; stems == train csv stems {set(st_) == set(ST['train'])}; test-stem {sum(k in ST['test'] for k in st_)}, val-stem {sum(k in ST['val'] for k in st_)}")
    tm = [json.loads(l) for l in open(f"{d}/test_manifest.jsonl")]
    print(f"    test manifest stems == ASR test stems {set(stem(x['audio_filepath']) for x in tm) == set(ST['test'])}")
for a in ("S", "M0.5"):
    for s in (1, 2, 3):
        d = f"{RUNS}/nemotron_{a}_seed{s}"
        for sp_ in ("val", "test"):
            tm = [json.loads(l) for l in open(f"{d}/{sp_}_manifest.jsonl")]
            print(f"nemotron {a} s{s} {sp_} manifest stems == ASR {sp_}: {set(stem(x['audio_filepath']) for x in tm) == set(ST[sp_])} ({len(tm)})")
for f in ("train", "val", "test"):
    st = os.stat(f"{L}/{f}_spm1023.csv")
    print(f"label {f} mtime", __import__("time").ctime(st.st_mtime))

# ---------------- (f) metadata vs plan
plan_txt = {}
for u in plan["units"]:
    for p in u["prompts"]:
        assert p["prompt_id"] not in plan_txt
        plan_txt[p["prompt_id"]] = (norm(p["text"]), u["variant"])
print("plan prompts", len(plan_txt))
pools = {e["norm"] for pp in "AB" for e in json.load(open(f"{D}/pool_{pp}.json"))}
print("plan texts == pool sentences:", {t for t, _ in plan_txt.values()} == pools, len({t for t, _ in plan_txt.values()}))
meta = sorted(glob.glob(f"{G}/FT_AUG_B8_*/synthetic/metadata/*.csv"))
mrows = [r for m in meta for r in csv.DictReader(open(m))]
byp = collections.defaultdict(list)
for r in mrows:
    byp[r["prompt_id"]].append(r)
print("metadata rows", len(mrows), "unique prompt ids", len(byp), "dup prompt ids", sum(len(v) > 1 for v in byp.values()),
      "missing vs plan", len(set(plan_txt) - set(byp)), "extra", len(set(byp) - set(plan_txt)))
mism = []
for pid, rs in byp.items():
    for r in rs:
        pt, var = plan_txt.get(pid, (None, None))
        if norm(r["transcript"]) != pt or r["norm_transcript"] != pt or stem(r["audio_path"]) != pid or r["variant"] != var:
            mism.append((pid, r["transcript"], pt, r["variant"], var, stem(r["audio_path"])))
print("metadata/plan mismatches:", len(mism), mism[:5])
info = json.load(open(f"{D}/synth_info.json"))
sa = rows(f"{D}/synth_all.csv")
bad = 0
for i, r in zip(info, sa):
    if i["rel_path"] != r[1] or norm(dec(r[3])) != plan_txt[i["prompt_id"]][0] or i["norm"] != plan_txt[i["prompt_id"]][0] or stem(r[1]) != i["prompt_id"]:
        bad += 1
print("synth_all/synth_info vs plan mismatches:", bad, "of", len(sa))
# ref used in metadata == plan unit ref for that variant
refmis = sum(r["reference_audio_path"] != next(u["ref_wav"] for u in plan["units"] if u["variant"] == r["variant"]) for r in mrows)
print("metadata reference_audio_path != plan ref_wav:", refmis)
# orphan wavs
wavs = glob.glob(f"{G}/FT_AUG_B8_*/synthetic/audio/bingge/train/*.wav")
orph = [w for w in wavs if stem(w) not in byp]
print("wav files", len(wavs), "orphans (no metadata row)", len(orph), [os.path.relpath(w, G) for w in orph])
print("orphan stems in plan:", [stem(w) in plan_txt for w in orph])
# audio_path in metadata exists and equals the rel_path used
miss = [r["audio_path"] for r in mrows if not os.path.exists(r["audio_path"])]
print("metadata audio missing:", len(miss))
# duration of file vs metadata (catches overwritten wavs)
import soundfile as sf
dd = [(r["prompt_id"], float(r["duration_sec"]), sf.info(r["audio_path"]).duration) for r in mrows]
dm = [x for x in dd if abs(x[1] - x[2]) > 0.02]
print("metadata duration != file duration (>20ms):", len(dm), dm[:5])

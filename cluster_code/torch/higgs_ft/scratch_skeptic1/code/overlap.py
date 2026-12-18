import csv, json, sys, collections
sys.path.insert(0, "/scratch/pa2753/higgs_gen")
from gen_higgs import normalize_text
sp = json.load(open("/scratch/pa2753/higgs_ft/scratch_skeptic1/data/splits.json"))
clips = sp["clips"]
norm2split = collections.defaultdict(list)
for k in ("tts_train", "tts_val", "tts_test"):
    for u in sp[k]:
        norm2split[clips[u]["norm"]].append(k)
asr = list(csv.DictReader(open("/scratch/th3482/LipVideoData/patient_legal298_legacy96_split_v1/split_assignments.csv")))
print("columns", list(asr[0].keys()))
print(collections.Counter((r["domain"], r["split"]) for r in asr))
for dom in ("legal", "legacy"):
    for spl in ("train", "val", "test"):
        s = {normalize_text(r["transcript"]) for r in asr if r["domain"] == dom and r["split"] == spl}
        cnt = collections.Counter()
        for n in s:
            if n in norm2split:
                cnt[",".join(sorted(set(norm2split[n])))] += 1
            else:
                cnt["not_in_tts_splits"] += 1
        print(dom, spl, "sentences", len(s), dict(cnt))
valn = {normalize_text(r["transcript"]) for r in asr if r["split"] == "val"}
print("ASR val sentences total", len(valn))
print("tts_train clips whose sentence in ASR val:", sum(1 for u in sp["tts_train"] if clips[u]["norm"] in valn), "of", len(sp["tts_train"]))
print("ASR-val sentences in tts_train:", sum(1 for n in valn if "tts_train" in norm2split.get(n, [])))
print("ASR-val in tts_val:", sum(1 for n in valn if "tts_val" in norm2split.get(n, [])), " in tts_test:", sum(1 for n in valn if "tts_test" in norm2split.get(n, [])))
# domain-specific for legal val (old legal_only held-out = legal val per memory)
lv = {normalize_text(r["transcript"]) for r in asr if r["split"] == "val" and r["domain"] == "legal"}
print("legal val: sentences", len(lv), "in tts_train", sum(1 for n in lv if "tts_train" in norm2split.get(n, [])),
      "clips in tts_train", sum(1 for u in sp["tts_train"] if clips[u]["norm"] in lv))
# label files used by ASR code
for dom in ("legal", "legacy", "merged"):
    for spl in ("train", "val", "test"):
        p = f"/scratch/th3482/LipVideoData/patient_legal298_legacy96_split_v1/labels/{dom}/{spl}.csv"
        rows = list(csv.reader(open(p)))
        print(dom, spl, len(rows))
# train-vs-train: how much do ASR train sentences overlap TTS train
tr = {normalize_text(r["transcript"]) for r in asr if r["split"] == "train"}
print("ASR train sentences", len(tr), "in tts_train", sum(1 for n in tr if "tts_train" in norm2split.get(n, [])))
# how many of the manifest 394 clips are in asr val clip-wise (incl dropped)
man = list(csv.DictReader(open("/scratch/th3482/TORGO/runs/patient_higgs_whisper_20260702_072656/manifests/patient_real_manifest.csv")))
print("manifest clips with sentence in ASR val:", sum(1 for r in man if normalize_text(r["transcript"]) in valn))

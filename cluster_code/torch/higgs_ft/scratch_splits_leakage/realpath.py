import csv, os, collections
R="/scratch/th3482/LipVideoData/patient_legal298_legacy96_split_v1"
man={os.path.basename(r["audio_path"]):os.path.realpath(r["audio_path"]) for r in csv.DictReader(open("/scratch/th3482/TORGO/runs/patient_higgs_whisper_20260702_072656/manifests/patient_real_manifest.csv"))}
c=collections.Counter(); ex=[]
for r in csv.DictReader(open(R+"/split_assignments.csv")):
    wav=R+"/"+r["rel_path"].replace(".mp4",".wav")
    # rel_path is relative to dataset_name dir
    wav=R+"/"+r["dataset_name"]+"/"+r["rel_path"].replace(".mp4",".wav")
    b=os.path.basename(wav)
    if not os.path.exists(wav): c["asr_wav_missing"]+=1; ex.append(wav); continue
    c["same_realpath" if os.path.realpath(wav)==man[b] else "different_realpath"]+=1
print(dict(c), ex[:2])

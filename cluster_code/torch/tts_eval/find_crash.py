import argparse, hashlib, sys, os
import prosody_metrics_v2 as pm
R="/scratch/th3482/TORGO/runs/patient_higgs_whisper_20260702_072656"
a=argparse.Namespace(pairs="/scratch/pa2753/tts_eval/pairs_patient_base.json", real_manifest=R+"/manifests/real_manifest.csv",
    synth_metadata=R+"/synthetic/metadata/*.csv", references_csv=R+"/manifests/references.csv")
items,_=pm.load_items(a)
order=sorted(range(len(items)), key=lambda i: hashlib.md5(items[i]["audio_path"].encode()).hexdigest())
mine=[items[i] for i in order[1::2]]
real=[it["audio_path"] for it in items if it["group"]=="real"]; pool=real[::max(1,len(real)//pm.PROFILE_POOL)][:pm.PROFILE_POOL]
pm._init_worker(pool)
print("clips", len(mine), flush=True)
for k,it in enumerate(mine[:int(os.environ.get("NCLIPS","100000"))]):
    print("TRY", k, it["group"], it["audio_path"], flush=True)
    pm._extract_job(it)
print("ALL OK", flush=True)

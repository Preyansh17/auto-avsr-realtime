#!/bin/bash
#SBATCH --job-name=sv_v18
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64GB
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/pa2753/synvid/logs/%x_%j.out
#SBATCH --open-mode=append
# Descriptive cross-check (not a gate rule): semg3 fine-tuned v1.8 lip model on phone-front-end crops of the pilot
# clips of the three candidates and of real s3_val + s3ov_val. Cluster only. Model alone, beam 10, ctc 0.1, no LM.
set -o pipefail
SV=/scratch/pa2753/synvid; V=$SV/v18check; D=/scratch/th3482/projects/auto-avsr/deliverables/semg3_phone_v1.8_pa_20261105
R=/scratch/th3482/Dysarthric_ASR/data/patients/splits/LATEST_combined/roles
mkdir -p $V/roles $V/crops
$SV/envs/usr2/bin/python - <<PY
import json, os
V = "$V"; SV = "$SV"; R = "$R"
def norm25(x):
    real = os.path.realpath(x["video_path"]); return real.split("/processed/v1/")[0] + "/processed/v1/_normalized_25p/" + x["take_id"] + ".mp4"
man = open(f"{V}/manifest.jsonl", "w"); roles = {}
for role in ("s3_val", "s3ov_val"):
    for l in open(f"{R}/{role}.jsonl"):
        if not l.strip(): continue
        x = json.loads(l); x.setdefault("take_id", os.path.basename(x["video_path"])[:-4])
        i = f"{role}__{x['take_id']}"; src = norm25(x)
        if not os.path.exists(src): print("missing 25p", src); continue
        man.write(json.dumps(dict(id=i, video=src)) + "\n")
        roles.setdefault(role, []).append(dict(video_path=f"{V}/crops/{i}.npz", rel_path=i, raw_sentence=x["transcript"], transcript=x["transcript"], id=i))
for g in ("ls", "keysync", "glsft"):
    for l in open(f"{SV}/pilot/pilot.jsonl"):
        p = json.loads(l); i = f"{g}__{p['pid']}"
        man.write(json.dumps(dict(id=i, video=f"{SV}/pilot/{g}/gen/{p['pid']}.mp4")) + "\n")
        roles.setdefault(f"pilot_{g}", []).append(dict(video_path=f"{V}/crops/{i}.npz", rel_path=i, raw_sentence=p["text"], transcript=p["text"], id=i,
                                                       template_text=p["template_text"], pingpong=p["pingpong"]))
for k, v in roles.items():
    with open(f"{V}/roles/{k}.jsonl", "w") as f:
        for r in v: f.write(json.dumps(r) + "\n")
    print(k, len(v))
PY
[ -s $V/manifest.jsonl ] || { echo "manifest empty"; exit 1; }
# phone front end (MediaPipe 0.10.21), 8 CPU shards
PIDS=""
for i in 0 1 2 3 4 5 6 7; do
  $SV/envs/devcrop/bin/python $D/code/ondevice_reference/devcrop.py --reference $V/ref \
    --recipe $D/code/hpc/third_party/server_ref_0298/SERVER_RECIPE.json \
    --task-model $D/code/third_party/usr2_e9e9c94/preprocessing/face_landmarker.task \
    --manifest $V/manifest.jsonl --out $V/crops --shard $i --nshards 8 > $V/devcrop_$i.log 2>&1 &
  PIDS="$PIDS $!"
done
for p in $PIDS; do wait $p || echo "devcrop $p exit $?"; done
echo "crops: $(ls $V/crops/*.npz | wc -l) / $(wc -l < $V/manifest.jsonl)"
[ $(ls $V/crops/*.npz 2>/dev/null | wc -l) -gt 300 ] || { echo "too few crops"; exit 1; }
cd $V
USR2_ROOT=$D/code/third_party/usr2_e9e9c94 DASR_SRC=$D/code/hpc/third_party/dasr_metrics \
  $SV/envs/usr2/bin/python $D/code/hpc/train_snapshot_849ef5f/usr2_eval.py --ckpt $D/model/semg3_usr2_F1_a075_20261027.pth \
  --backbone resnet_transformer_huge --modality v --split-root $V --roles s3_val s3ov_val pilot_ls pilot_keysync pilot_glsft \
  --beam 10 --ctc-weight 0.1 --nbest 1 --run-dir $V/run

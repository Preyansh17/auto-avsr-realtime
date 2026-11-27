#!/bin/bash
#SBATCH --job-name=a25_prep
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --output=/scratch/pa2753/synvid/a25/logs/%x_%j.out
# A25 (PLAN 7.18) CPU prep: Tianyu-split roles + manifests (a25_prep.py), devcrop of the 65 val65 clips (deliverable
# devcrop.py, same args as t2m2/code/devcrop.sbatch), Qwen2.5-0.5B (v1.8 LM revision) download for the chain.
set -eo pipefail
SV=/scratch/pa2753/synvid; A=$SV/a25; D=/scratch/th3482/projects/auto-avsr/deliverables/semg3_phone_v1.8_pa_20261105
export PYTHONNOUSERSITE=1
$SV/envs/usr2/bin/python $A/code/a25_prep.py
mkdir -p $A/crops/logs; PIDS=""
for i in $(seq 0 7); do
  $SV/envs/devcrop/bin/python $D/code/ondevice_reference/devcrop.py --reference $SV/v18check/ref \
    --recipe $D/code/hpc/third_party/server_ref_0298/SERVER_RECIPE.json \
    --task-model $D/code/third_party/usr2_e9e9c94/preprocessing/face_landmarker.task \
    --manifest $A/crops/devcrop_manifest.jsonl --out $A/crops/npz --shard $i --nshards 8 > $A/crops/logs/devcrop_$i.log 2>&1 &
  PIDS="$PIDS $!"
done
for p in $PIDS; do wait $p || echo "devcrop $p exit $?"; done
echo "val65 crops: $(ls $A/crops/npz/*.npz | wc -l) / $(wc -l < $A/crops/devcrop_manifest.jsonl)"
Q=$SV/models/Qwen2.5-0.5B; mkdir -p $Q
for f in config.json generation_config.json model.safetensors tokenizer.json tokenizer_config.json vocab.json merges.txt; do
  [ -s $Q/$f ] || curl -sSfL -o $Q/$f https://huggingface.co/Qwen/Qwen2.5-0.5B/resolve/060db6499f32faf8b98477b0a26969ef7d8b9987/$f || echo "QWEN $f FAILED"
done
ls $SV/models/Qwen2.5-0.5B; echo PREP DONE

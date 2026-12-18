#!/bin/bash
#SBATCH --job-name=sv_v18_3b
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64GB
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/pa2753/synvid/logs/%x_%j.out
#SBATCH --open-mode=append
# Phase 3b descriptive v1.8 judge on the 3b arm outputs (crops reuse v18check/ref). Descriptive cross-check (not a gate rule): semg3 fine-tuned v1.8 lip model on phone-front-end crops of the pilot
# clips of the three candidates and of real s3_val + s3ov_val. Cluster only. Model alone, beam 10, ctc 0.1, no LM.
set -o pipefail
SV=/scratch/pa2753/synvid; V=$SV/phase3b/v18; D=/scratch/th3482/projects/auto-avsr/deliverables/semg3_phone_v1.8_pa_20261105
R=/scratch/th3482/Dysarthric_ASR/data/patients/splits/LATEST_combined/roles
mkdir -p $V/roles $V/crops
$SV/envs/usr2/bin/python $SV/phase3b/v18_3b_roles.py
[ -s $V/manifest.jsonl ] || { echo "manifest empty"; exit 1; }
# phone front end (MediaPipe 0.10.21), 8 CPU shards
PIDS=""
for i in 0 1 2 3 4 5 6 7; do
  $SV/envs/devcrop/bin/python $D/code/ondevice_reference/devcrop.py --reference $SV/v18check/ref \
    --recipe $D/code/hpc/third_party/server_ref_0298/SERVER_RECIPE.json \
    --task-model $D/code/third_party/usr2_e9e9c94/preprocessing/face_landmarker.task \
    --manifest $V/manifest.jsonl --out $V/crops --shard $i --nshards 8 > $V/devcrop_$i.log 2>&1 &
  PIDS="$PIDS $!"
done
for p in $PIDS; do wait $p || echo "devcrop $p exit $?"; done
echo "crops: $(ls $V/crops/*.npz | wc -l) / $(wc -l < $V/manifest.jsonl)"
[ $(ls $V/crops/*.npz 2>/dev/null | wc -l) -gt 250 ] || { echo "too few crops"; exit 1; }
cd $V
USR2_ROOT=$D/code/third_party/usr2_e9e9c94 DASR_SRC=$D/code/hpc/third_party/dasr_metrics \
  $SV/envs/usr2/bin/python $D/code/hpc/train_snapshot_849ef5f/usr2_eval.py --ckpt $D/model/semg3_usr2_F1_a075_20261027.pth \
  --backbone resnet_transformer_huge --modality v --split-root $V --roles p3b_rate_a p3b_rate_b p3b_own \
  --beam 10 --ctc-weight 0.1 --nbest 1 --run-dir $V/run

$SV/envs/usr2/bin/python $SV/phase3b/v18_3b_score.py $V/run $V/roles p3b_rate_a p3b_rate_b p3b_own

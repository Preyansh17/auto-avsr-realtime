#!/bin/bash
#SBATCH --job-name=a21_rawaug
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64GB
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/pa2753/synvid/a21/logs/%x_%j.out
# A21 step 5, arm F: phone front end with --rawaug 1 (phone-like warp of the SOURCE frames before landmarking: low-angle
# perspective, roll / shift / scale shake, motion blur, gain, gamma, contrast) on the 570 unique training clips. CPU, resumable.
set -o pipefail
SV=/scratch/pa2753/synvid; O=$SV/a21/F; C=$SV/a21/code; D=/scratch/th3482/projects/auto-avsr/deliverables/semg3_phone_v1.8_pa_20261105
export PYTHONNOUSERSITE=1
mkdir -p $O/logs $O/npz
$SV/envs/usr2/bin/python $C/a21_rawaug.py manifest
PIDS=""
for i in $(seq 0 15); do
  $SV/envs/devcrop/bin/python $D/code/ondevice_reference/devcrop.py --reference $SV/v18check/ref \
    --recipe $D/code/hpc/third_party/server_ref_0298/SERVER_RECIPE.json \
    --task-model $D/code/third_party/usr2_e9e9c94/preprocessing/face_landmarker.task \
    --manifest $O/devcrop_manifest.jsonl --out $O/npz --rawaug 1 --rawaug-scale 1.0 --shard $i --nshards 16 > $O/logs/devcrop_$i.log 2>&1 &
  PIDS="$PIDS $!"
done
for p in $PIDS; do wait $p || echo "devcrop $p exit $?"; done
grep -h -i "error\|traceback" $O/logs/*.log | head -20
$SV/envs/usr2/bin/python $C/a21_rawaug.py rows

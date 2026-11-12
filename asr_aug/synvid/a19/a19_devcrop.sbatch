#!/bin/bash
#SBATCH --job-name=a19_devcrop
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32GB
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/pa2753/synvid/a19/logs/%x_%j.out
# A19: devcrop of the offline-set clips (same call as t2m2/devcrop.sbatch), then role files and the combined split root.
set -o pipefail
SV=/scratch/pa2753/synvid; O=$SV/a19/crops; D=/scratch/th3482/projects/auto-avsr/deliverables/semg3_phone_v1.8_pa_20261105
mkdir -p $O/logs $SV/a19/split/roles
PIDS=""
for i in $(seq 0 7); do
  $SV/envs/devcrop/bin/python $D/code/ondevice_reference/devcrop.py --reference $SV/v18check/ref \
    --recipe $D/code/hpc/third_party/server_ref_0298/SERVER_RECIPE.json \
    --task-model $D/code/third_party/usr2_e9e9c94/preprocessing/face_landmarker.task \
    --manifest $SV/a19/devcrop_manifest.jsonl --out $O/npz --shard $i --nshards 8 > $O/logs/devcrop_$i.log 2>&1 &
  PIDS="$PIDS $!"
done
for p in $PIDS; do wait $p || echo "devcrop $p exit $?"; done
echo "crops: $(ls $O/npz/*.npz | wc -l) / $(wc -l < $SV/a19/devcrop_manifest.jsonl)"
$SV/envs/usr2/bin/python $SV/a19/code/a19_prep.py roles
for f in $SV/v0/split/roles/*.jsonl; do ln -sf $f $SV/a19/split/roles/$(basename $f); done
ln -sf $SV/v0/split/W.txt $SV/a19/split/W.txt
ls $SV/a19/split/roles

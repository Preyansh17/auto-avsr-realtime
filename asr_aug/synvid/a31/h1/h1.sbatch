#!/bin/bash
#SBATCH --job-name=a31_h1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=8:00:00
#SBATCH --output=/scratch/pa2753/synvid/a31/logs/%x_%j.out
# PLAN 7.31.3 H1 (CPU): per fold, warp the C2 raw clips with real in-home motion (h1_warp.py, 32 shards) -> devcrop (16 shards, phone
# settings as the gate) -> manifest x1200_v7h<f>_hh (stop < 90 % kept) -> QA (h1_qa.py, stop if outside the in-home band).
set -eo pipefail
SV=/scratch/pa2753/synvid; X=$SV/a31/code; PY=$SV/envs/devcrop/bin/python; D=/scratch/th3482/projects/auto-avsr/deliverables/semg3_phone_v1.8_pa_20261105
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 OPENCV_FFMPEG_THREADS=1
for f in 1 2; do
  for i in $(seq 0 31); do $PY $X/h1_warp.py warp $f $i 32 > $SV/a31/h1/warp_F${f}_$i.log 2>&1 & done; wait
  grep -h "done" $SV/a31/h1/warp_F${f}_*.log | awk '{n+=$4; s+=$6} END {print "F'$f' warped", n, "skipped", s}'
  $PY $X/h1_warp.py prep $f
  G=$SV/a31/h1/F$f; mkdir -p $G/logs
  for i in $(seq 0 15); do
    $PY $D/code/ondevice_reference/devcrop.py --reference $SV/v18check/ref \
      --recipe $D/code/hpc/third_party/server_ref_0298/SERVER_RECIPE.json \
      --task-model $D/code/third_party/usr2_e9e9c94/preprocessing/face_landmarker.task \
      --manifest $G/devcrop_manifest.jsonl --out $G/npz --shard $i --nshards 16 > $G/logs/devcrop_$i.log 2>&1 &
  done; wait
  $PY $X/h1_warp.py manifest $f
done
$PY $X/h1_qa.py
echo "a31 h1 done $(date)"

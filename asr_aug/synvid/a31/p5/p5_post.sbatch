#!/bin/bash
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=2:00:00
# PLAN 7.31.8f: CPU half of the P5 gate on Torch, after the BigPurple check (bp_check.sbatch): manifest -> devcrop (4 shards, same
# command / recipe / reference as a24/code/gate.sbatch) -> a21_post train (= the old a31p5_man job). rows / judge are skipped (QA only,
# NOSCORE run; train reads only check.jsonl + npz). Env: A21_ITEMS, A21_G, CH (cNN).
set -euo pipefail
SV=/scratch/pa2753/synvid; C=$SV/a21/code; G=${A21_G:?}; PY=$SV/envs/usr2/bin/python
D=/scratch/th3482/projects/auto-avsr/deliverables/semg3_phone_v1.8_pa_20261105
export C_INCLUDE_PATH=$SV/envs/uvpython/cpython-3.12.15-linux-x86_64-gnu/include/python3.12${C_INCLUDE_PATH:+:$C_INCLUDE_PATH}
export PYTHONNOUSERSITE=1 A21_ITEMS A21_G
mkdir -p $G/npz $G/logs
$PY $C/a21_post.py $G manifest
for i in 0 1 2 3; do
  $SV/envs/devcrop/bin/python $D/code/ondevice_reference/devcrop.py --reference $SV/v18check/ref \
    --recipe $D/code/hpc/third_party/server_ref_0298/SERVER_RECIPE.json \
    --task-model $D/code/third_party/usr2_e9e9c94/preprocessing/face_landmarker.task \
    --manifest $G/devcrop_manifest.jsonl --out $G/npz --shard $i --nshards 4 > $G/logs/devcrop_$i.log 2>&1 &
done
wait
$PY $C/a21_post.py $G train xg_v7p5_${CH:?}

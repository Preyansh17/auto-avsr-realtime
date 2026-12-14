#!/bin/bash
#SBATCH --job-name=a32
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=3:00:00
#SBATCH --output=/scratch/pa2753/synvid/a32/logs/%x_%j.out
# PLAN 8.1 / 8.1b / 8.1a phase A. usage: sbatch --account=... --job-name=a32_<mode> a32.sbatch <mode>
#   s0     step 0 inventory (s0_inventory.py)
#   instr  instrument checks: threshold, detector necessary checks, spectrum, floors, separation, planted defects (instr.py)
#   annot  annotation sample for the team session (annot_prep.py; devcrop env for cv2)
set -eo pipefail
SV=/scratch/pa2753/synvid; X=$SV/a32/code; export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
case "$1" in
  s0)    $SV/envs/usr2/bin/python $X/s0_inventory.py ;;
  instr) $SV/envs/usr2/bin/python $X/instr.py ;;
  annot) $SV/envs/devcrop/bin/python $X/annot_prep.py ;;
  recrop)  # 8.1b.9: same command / recipe / reference as a24/code/gate.sbatch and a31/p5/p5_post.sbatch
    D=/scratch/th3482/projects/auto-avsr/deliverables/semg3_phone_v1.8_pa_20261105; G=$SV/a32/recrop
    export C_INCLUDE_PATH=$SV/envs/uvpython/cpython-3.12.15-linux-x86_64-gnu/include/python3.12${C_INCLUDE_PATH:+:$C_INCLUDE_PATH}
    MF=${2:-failed}; $SV/envs/usr2/bin/python $X/recrop.py $MF; mkdir -p $G/logs
    case $MF in lora) MAN=$G/lora_manifest.jsonl ;; only:*) MAN=$G/devcrop_${MF#only:}.jsonl ;; *) MAN=$G/devcrop_manifest.jsonl ;; esac
    for i in 0 1 2 3 4 5 6 7; do
      OMP_NUM_THREADS=2 $SV/envs/devcrop/bin/python $D/code/ondevice_reference/devcrop.py --reference $SV/v18check/ref \
        --recipe $D/code/hpc/third_party/server_ref_0298/SERVER_RECIPE.json \
        --task-model $D/code/third_party/usr2_e9e9c94/preprocessing/face_landmarker.task \
        --manifest $MAN --out $G/npz --shard $i --nshards 8 > $G/logs/devcrop_${MF#only:}_$i.log 2>&1 &
    done
    wait; ls $G/npz | wc -l ;;
  rank)  $SV/envs/usr2/bin/python $X/rank.py ;;
  v5)    $SV/envs/usr2/bin/python $X/rank_v5.py ;;
  poolcheck) $SV/envs/usr2/bin/python $X/pool/pool_check.py ;;
  dread) $SV/envs/usr2/bin/python $X/d/rank_d.py ;;
  *) echo "unknown mode $1"; exit 2 ;;
esac
echo "a32 $1 done $(date)"

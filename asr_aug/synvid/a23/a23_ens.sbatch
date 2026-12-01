#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=4:00:00
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --output=/scratch/pa2753/synvid/a23/logs/%x_%j.out
# PLAN 7.23.8 T7: output ensemble of the five 4-seed soups. Rebuilds the four Torch soups' WiSE 0.75 checkpoints (deleted after their
# eval) from each soup's ingredients.txt in the same order (a25_soup / a23_soupx path), then a23_ensdec.py (5 members, id view) and
# a23_ens.py (e5 / e2a / e2b predictions + member check). Restart-safe (finished checkpoints / roles are kept).
# usage: sbatch -J a23_ens --constraint="a100|h100|h200" a23_ens.sbatch   (80 GB GPU: five Huge models resident)
set -eo pipefail
SV=/scratch/pa2753/synvid; D=/scratch/th3482/projects/auto-avsr/deliverables/semg3_phone_v1.8_pa_20261105
export USR2_ROOT=$D/code/third_party/usr2_e9e9c94 DASR_SRC=$D/code/hpc/third_party/dasr_metrics V1_CODE=$SV/v1/code
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
A=$SV/a25; A23=$SV/a23; E=$A23/ens; PY=$SV/envs/usr2/bin/python; SR=$A/split; CK=$SV/models/usr2/vsr_huge_hr.pth
ROLES="a20_home a19_s3_oov a19_s3ov_test a19_s3_test a21_v34_test t_val65"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; mkdir -p $E/ckpt; cd $USR2_ROOT
for pair in T0t:T0t/soup T6oof:T6oof/soup T0tR2:T0t/soupR2 T6oofR2:T6oof/soupR2; do
  n=${pair%%:*}; d=$A/runs/${pair#*:}
  [ -f $E/ckpt/$n.pth ] && continue
  FT=$(grep . $d/ingredients.txt | tr '\n' ' '); [ $(echo $FT | wc -w) -eq 4 ] || { echo "bad ingredients $d"; exit 2; }
  B=$E/ckpt/_build_${n}_$SLURM_JOB_ID; rm -rf $B
  $PY $SV/v1/code/usr2_ft_v1.py wise --ckpt $CK --split-root $SR --run-dir $B --ft $FT --alpha 0.75
  mv $B/wise_a0.75.pth $E/ckpt/$n.pth; rm -rf $B; echo "built $n from $FT"
done
$PY $A23/code/a23_ensdec.py --models stock=$A23/t0soup/wise_a0.75.pth T0t=$E/ckpt/T0t.pth T6oof=$E/ckpt/T6oof.pth \
  T0tR2=$E/ckpt/T0tR2.pth T6oofR2=$E/ckpt/T6oofR2.pth --split-root $SR --roles $ROLES --run-dir $E/run --check-forced 5
$PY $A23/code/a23_ens.py --run-dir $E/run --roles $ROLES --ens e5=0,1,2,3,4 e2a=1,2 e2b=3,4 \
  --member-preds stock=$A23/runs/stock/evaluation T0t=$A/runs/T0t/soup/a0.75/evaluation T6oof=$A/runs/T6oof/soup/a0.75/evaluation \
  T0tR2=$A/runs/T0t/soupR2/a0.75/evaluation T6oofR2=$A/runs/T6oof/soupR2/a0.75/evaluation
echo "a23 ens done $(date)"

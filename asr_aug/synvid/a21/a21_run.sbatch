#!/bin/bash
#SBATCH --job-name=a21
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/pa2753/synvid/a21/logs/%x_%j.out
#SBATCH --open-mode=append
# A21 arm $ARM seed $SEED (README A21). Resumable.
#   ARM=P      : stage 1 = a20_R_train + man/P.jsonl, stage 2 = arm-R recipe from the stage-1 checkpoint (real only).
#   ARM=<name> : screen arm, a20_R_train + man/<name>.jsonl (G0s, later generators, mix). Recipe = A20 arm RS.
# sbatch --account=<A> --partition=a100,l40s,h100,h200 --comment="preemption=yes;requeue=true" --export=ALL,SEED=1,ARM=G0s a21_run.sbatch
set -eo pipefail
SV=/scratch/pa2753/synvid; O=$SV/a21; C=$SV/v1/code; PY=$SV/envs/usr2/bin/python
D=/scratch/th3482/projects/auto-avsr/deliverables/semg3_phone_v1.8_pa_20261105
export USR2_ROOT=$D/code/third_party/usr2_e9e9c94 DASR_SRC=$D/code/hpc/third_party/dasr_metrics PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4
CK=$SV/models/usr2/vsr_huge_hr.pth; SR=$SV/a20/split; SEED=${SEED:?}; ARM=${ARM:?}; R=$O/${RUNS:-runs}/$ARM/seed$SEED; mkdir -p $R
# RUNS=runs2: retrain for the extra test set; ARM=R (real only, 1,000 updates) and ARM=R2k (real only, 2,000 updates) allowed.
UPD=1000; [ $ARM = R2k ] && UPD=2000
EXTRA_ROLES=""; [ "${RUNS:-runs}" != runs ] && EXTRA_ROLES=a21_v34_test
case $ARM in R|R2k) ;; *) [ -f $O/man/$ARM.jsonl ] || { echo "no manifest for $ARM"; exit 2; };; esac
nvidia-smi --query-gpu=name --format=csv,noheader; cd $USR2_ROOT
train() {  # $1 init checkpoint, $2 run dir, rest = extra args
  local ck=$1 rd=$2; shift 2
  $PY $C/usr2_ft_v1.py train --ckpt $ck --split-root $SR --run-dir $rd --seg longest --updates $UPD --eval-every 100 \
    --warmup 100 --accum 4 --lr 2e-5 --seed $SEED --video-aug --aug-affine 4,3,0.05 --aug-photo --aug-speed 0.85,1.15 \
    --aug-trunc 0.3 --train-role a20_R_train --val-role v0_val --resume-every-min 5 "$@"
}
if [ ! -f $R/train_done.json ]; then
  if [ $ARM = P ]; then
    mkdir -p $R/stage1
    [ -f $R/stage1/train_done.json ] || train $CK $R/stage1 --extra-train-jsonl $O/man/P.jsonl
    train $R/stage1/best.pth $R
  elif [ $ARM = R ] || [ $ARM = R2k ]; then
    train $CK $R
  else
    train $CK $R --extra-train-jsonl $O/man/$ARM.jsonl
  fi
fi
[ -f $R/wise_a0.75.pth ] || $PY $C/usr2_ft_v1.py wise --ckpt $CK --split-root $SR --run-dir $R --ft $R/best.pth --alpha 0.75
for a in 0.75 1.0; do
  M=$R/best.pth; [ $a = 0.75 ] && M=$R/wise_a0.75.pth
  [ -f $R/a$a/summary.json ] || $PY $C/usr2_eval.py --ckpt $M --backbone resnet_transformer_huge --modality v \
    --split-root $SR --beam 10 --ctc-weight 0.1 --nbest 5 --nbest-keep 20 \
    --roles a20_home a19_s3_oov a19_s3ov_test a19_s3_test $EXTRA_ROLES --run-dir $R/a$a
done
rm -f $R/wise_a0.75.pth $R/best.pth $R/resume*.pt $R/stage1/best.pth $R/stage1/resume*.pt
echo "a21 $ARM seed $SEED done"

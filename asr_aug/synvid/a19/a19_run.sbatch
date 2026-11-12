#!/bin/bash
#SBATCH --job-name=a19
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/pa2753/synvid/a19/logs/%x_%j.out
#SBATCH --open-mode=append
# A19 arm $ARM seed $SEED. A0/A1: reuse kept best.pth (decode only). A3x1/A3x5: retrain as A18 into runs_a19, then decode.
# sbatch --account=<A> --partition=a100,l40s,h100,h200 --comment="preemption=yes;requeue=true" --export=ALL,SEED=4,ARM=A3x1 a19_run.sbatch
set -eo pipefail
SV=/scratch/pa2753/synvid; V=$SV/v0; C=$SV/v1/code; PY=$SV/envs/usr2/bin/python
D=/scratch/th3482/projects/auto-avsr/deliverables/semg3_phone_v1.8_pa_20261105
export USR2_ROOT=$D/code/third_party/usr2_e9e9c94 DASR_SRC=$D/code/hpc/third_party/dasr_metrics PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4
CK=$SV/models/usr2/vsr_huge_hr.pth; SEED=${SEED:?}; ARM=${ARM:?}; TSR=$V/split; ESR=$SV/a19/split
case $ARM in
  A0|A1) R=$V/runs/$ARM/seed$SEED; [ -f $R/best.pth ] || { echo "missing $R/best.pth"; exit 3; } ;;
  A3x1) R=$V/runs_a19/$ARM/seed$SEED; MAN=$SV/v3/v3_S_gen.jsonl ;;
  A3x5) R=$V/runs_a19/$ARM/seed$SEED; MAN=$SV/a18/a18_A3x5.jsonl ;;
  *) echo "bad ARM"; exit 2 ;;
esac
mkdir -p $R; nvidia-smi --query-gpu=name --format=csv,noheader; cd $USR2_ROOT
if [ -n "$MAN" ] && [ ! -f $R/train_done.json ]; then
  $PY $C/usr2_ft_v1.py train --ckpt $CK --split-root $TSR --run-dir $R --seg longest --updates 1000 --eval-every 100 \
    --warmup 100 --accum 4 --lr 2e-5 --seed $SEED --video-aug --aug-affine 4,3,0.05 --aug-photo --aug-speed 0.85,1.15 \
    --aug-trunc 0.3 --train-role v0_A0_train --extra-train-jsonl $MAN --val-role v0_val --resume-every-min 5
fi
[ -f $R/wise_a0.75.pth ] || $PY $C/usr2_ft_v1.py wise --ckpt $CK --split-root $TSR --run-dir $R --ft $R/best.pth --alpha 0.75
for a in 0.75 1.0; do
  M=$R/best.pth; [ $a = 0.75 ] && M=$R/wise_a0.75.pth
  [ -f $R/a19_a$a/summary.json ] || $PY $C/usr2_eval.py --ckpt $M --backbone resnet_transformer_huge --modality v \
    --split-root $ESR --beam 10 --ctc-weight 0.1 --nbest 5 --nbest-keep 20 \
    --roles v0_T a19_s3_oov a19_s3ov_test a19_s3_test --run-dir $R/a19_a$a
done
rm -f $R/wise_a0.75.pth $R/resume*.pt; [ -n "$MAN" ] && rm -f $R/best.pth
echo "a19 $ARM seed $SEED done"

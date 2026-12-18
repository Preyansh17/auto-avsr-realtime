#!/bin/bash
#SBATCH --job-name=sv_t2m1b_v18
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64GB
#SBATCH --time=00:45:00
#SBATCH --output=/scratch/pa2753/synvid/logs/%x_%j.out
#SBATCH --open-mode=append
# t2m step 1: descriptive v1.8 judge (cluster only, model alone, beam 10, ctc 0.1, no LM).
set -eo pipefail
SV=/scratch/pa2753/synvid; V=$SV/t2m/step1b/v18; D=/scratch/th3482/projects/auto-avsr/deliverables/semg3_phone_v1.8_pa_20261105
$SV/envs/usr2/bin/python $SV/t2m/t2m1b_v18_roles.py
cd $V
USR2_ROOT=$D/code/third_party/usr2_e9e9c94 DASR_SRC=$D/code/hpc/third_party/dasr_metrics \
  $SV/envs/usr2/bin/python $D/code/hpc/train_snapshot_849ef5f/usr2_eval.py --ckpt $D/model/semg3_usr2_F1_a075_20261027.pth \
  --backbone resnet_transformer_huge --modality v --split-root $V --roles t2m_a t2m_b t2m_c t2m_a_real t2m_c_real \
  --beam 10 --ctc-weight 0.1 --nbest 1 --run-dir $V/run
$SV/envs/usr2/bin/python $SV/t2m/t2m1b_v18_score.py

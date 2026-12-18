#!/bin/bash
#SBATCH --job-name=a23_bpsoup
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=1:00:00
#SBATCH --output=/gpfs/scratch/pa2753/synvid/a23/logs/%x_%j.out
# PLAN 7.23: T0 soup (uniform seeds 1,3,7,42 + WiSE 0.75 with released USR2) built on BigPurple, where the seeds live; copied to Torch.
set -eo pipefail
SV=/gpfs/scratch/pa2753/synvid; export USR2_ROOT=$SV/ext/usr2_e9e9c94 DASR_SRC=$SV/ext/dasr_metrics PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4
R=$SV/a23/t0soup/_build_$SLURM_JOB_ID; mkdir -p $R; cd $USR2_ROOT
$SV/envs/usr2/bin/python $SV/v1/code/usr2_ft_v1.py wise --ckpt $SV/models/usr2/vsr_huge_hr.pth --split-root $SV/a25/split --run-dir $R \
  --ft $SV/a25/runs/T0/seed1/best.pth $SV/a25/runs/T0/seed3/best.pth $SV/a25/runs/T0/seed7/best.pth $SV/a25/runs/T0/seed42/best.pth --alpha 0.75
mv $R/wise_a0.75.pth $SV/a23/t0soup/wise_a0.75.pth; rm -rf $R; md5sum $SV/a23/t0soup/wise_a0.75.pth; ls -l $SV/a23/t0soup/
echo BPSOUP DONE

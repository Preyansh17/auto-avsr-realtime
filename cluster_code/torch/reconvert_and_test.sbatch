#!/bin/bash
#SBATCH --job-name=reconvert_and_test
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64GB
#SBATCH --gres=gpu:1
#SBATCH --partition=l40s_public
#SBATCH --time=0:30:00
#SBATCH --output=/scratch/pa2753/auto-avsr/output/%x_%j.out
#SBATCH --account=torch_pr_39_tandon_advanced
export TMPDIR=/scratch/pa2753/.tmp
export HF_HOME=/scratch/pa2753/hf_cache
export PATH=/scratch/pa2753/envs/simulstream/bin:$PATH
export LD_LIBRARY_PATH=/scratch/pa2753/envs/simulstream/lib:$LD_LIBRARY_PATH
/scratch/pa2753/envs/simulstream/bin/python /scratch/pa2753/reconvert_and_test.py
echo "Finished at $(date)"

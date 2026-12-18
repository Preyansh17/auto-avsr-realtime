#!/bin/bash
#SBATCH --job-name=test_plain_transcribe2
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16GB
#SBATCH --time=0:10:00
#SBATCH --gres=gpu:1
#SBATCH --output=/scratch/pa2753/auto-avsr/output/%x_%j.out
#SBATCH --account=torch_pr_39_tandon_advanced
export PATH=/scratch/pa2753/envs/simulstream/bin:$PATH
/scratch/pa2753/envs/simulstream/bin/python /scratch/pa2753/test_plain_transcribe.py

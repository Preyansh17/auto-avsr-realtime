#!/bin/bash
#SBATCH --job-name=verify_conversion
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32GB
#SBATCH --time=0:20:00
#SBATCH --output=/scratch/pa2753/auto-avsr/output/%x_%j.out
#SBATCH --account=torch_pr_39_tandon_advanced
/scratch/pa2753/envs/simulstream/bin/python /scratch/pa2753/verify_conversion.py
echo "Finished at $(date)"

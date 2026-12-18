#!/usr/bin/env bash
#SBATCH -A torch_pr_60_general
#SBATCH -p cs
#SBATCH -J f1b_la_syn1
#SBATCH -t 0:40:00
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -o /scratch/pa2753/f1/logs/f1b_la_syn1.%j.log
cd /scratch/pa2753/f1/work/lb_attr/syn
/scratch/pa2753/f1/env/bin/python -u -I syn1.py

#!/bin/bash
#SBATCH -J f1b_pxver
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH -t 0:30:00
#SBATCH -o /scratch/pa2753/f1/work/proxy_verify/logs/ver_%x_%j.out
set -euo pipefail
/scratch/pa2753/f1/env/bin/python -u -I /scratch/pa2753/f1/work/proxy_verify/verify.py

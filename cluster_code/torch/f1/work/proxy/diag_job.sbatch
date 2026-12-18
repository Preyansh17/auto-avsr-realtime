#!/bin/bash
#SBATCH -J f1b_pxdiag
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH -t 0:30:00
#SBATCH -o /scratch/pa2753/f1/work/proxy/logs/diag_%x_%j.out
set -euo pipefail
R=/scratch/pa2753/f1
$R/env/bin/python -u -I $R/work/proxy/diag.py

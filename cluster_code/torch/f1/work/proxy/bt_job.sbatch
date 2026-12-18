#!/bin/bash
#SBATCH -J f1b_pxbt
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 0:40:00
#SBATCH -o /scratch/pa2753/f1/work/proxy/logs/bt_%x_%j.out
set -euo pipefail
R=/scratch/pa2753/f1
$R/env/bin/python -u -I $R/work/proxy/backtest.py

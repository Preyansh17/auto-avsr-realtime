#!/bin/bash
unset PYTHONPATH
source /scratch/pa2753/pb_eval/pb_env.sh
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
cd /scratch/pa2753/higgs_ft/scratch_oov_listening
nice -n 19 timeout 600 $PB_PY oov_probe.py score --ft-run /scratch/pa2753/gen_runs/LP_low5_s1 --zs-run /scratch/pa2753/gen_runs/R1b_stitch10_s1 --sentences-file smoke2_sentences.json --per compute --out-dir score_smoke2
echo EXIT=$?

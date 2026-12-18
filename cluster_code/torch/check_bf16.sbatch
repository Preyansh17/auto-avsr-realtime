#!/bin/bash
#SBATCH --job-name=check_bf16
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24GB
#SBATCH --time=0:10:00
#SBATCH --output=/scratch/pa2753/auto-avsr/output/%x_%j.out
#SBATCH --account=torch_pr_39_tandon_advanced
/scratch/pa2753/envs/simulstream/bin/python -c "
import torch
base = \"/scratch/pa2753/experiments/whisper_asr/whisper_largev3_specaug_3way_full_seed1/openai_format/\"
old = torch.load(base + \"large-v3-patient-ft-CORRUPT-do-not-use.pt\", map_location=\"cpu\")[\"model_state_dict\"]
new = torch.load(base + \"large-v3-patient-ft-v2.pt\", map_location=\"cpu\")[\"model_state_dict\"]
mismatch = sum(0 if torch.equal(new[k].to(torch.bfloat16).half(), old[k]) else 1 for k in new)
print(\"tensors where old != fp16(bf16(new)):\", mismatch, \"/\", len(new))
"

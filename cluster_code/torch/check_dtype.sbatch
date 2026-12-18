#!/bin/bash
#SBATCH --job-name=check_dtype
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16GB
#SBATCH --time=0:10:00
#SBATCH --output=/scratch/pa2753/auto-avsr/output/%x_%j.out
#SBATCH --account=torch_pr_39_tandon_advanced
/scratch/pa2753/envs/simulstream/bin/python -c "
import torch, collections
sd = torch.load(\"/scratch/pa2753/experiments/whisper_asr/whisper_largev3_specaug_3way_full_seed1/openai_format/large-v3-patient-ft-CORRUPT-do-not-use.pt\", map_location=\"cpu\")[\"model_state_dict\"]
print(collections.Counter(str(v.dtype) for v in sd.values()))
"

#!/bin/bash
#SBATCH --job-name=bp_build_usr2
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --output=/gpfs/scratch/pa2753/synvid/logs/%x_%j.out
# PLAN 7.14 trainings on BigPurple: usr2 training env (same pins as Torch envs/usr2 minus the ibug face packages, which
# only the crop pipeline uses) + USR 2.0 Huge checkpoint from its public Google Drive id (as build_env_usr2.sbatch).
set -eo pipefail
export UV_CACHE_DIR=/gpfs/scratch/pa2753/uv_cache UV_PYTHON_INSTALL_DIR=/gpfs/scratch/pa2753/uv_python
B=/gpfs/scratch/pa2753/synvid; E=$B/envs/usr2; U=~/.local/bin/uv
[ -x $E/bin/python ] || $U venv -q --python 3.10 $E
$U pip install -q --python $E/bin/python torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu121
$U pip install -q --python $E/bin/python -r $B/envs/usr2_req.txt
$E/bin/python -c "import torch,torchvision,torchaudio,pytorch_lightning as pl,hydra,sentencepiece,av,cv2;print('OK',torch.__version__,pl.__version__)"
M=$B/models/usr2; mkdir -p $M; cd $M
[ -s vsr_huge_hr.pth ] || $E/bin/gdown -q 1LzFOTYu45zCLOHGVLQt7pMGjw6jmmo9Y -O vsr_huge_hr.pth
ls -la $M; sha256sum $M/vsr_huge_hr.pth

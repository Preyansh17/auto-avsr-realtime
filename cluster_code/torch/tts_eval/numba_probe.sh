#!/bin/bash
echo host $(hostname); lscpu | grep -E "Model name|Flags" | cut -c1-90
P=/scratch/pa2753/envs/nemo_asr/bin/python
T="import numpy as np, librosa; w=np.random.randn(16000*3).astype(np.float32)*0.1; f0,_,_=librosa.pyin(w,fmin=50,fmax=400,sr=16000,frame_length=1024,hop_length=160); print(\"pyin ok\", f0.shape)"
echo "--- default"; $P -c "$T" 2>&1 | grep -vE "Warning|warn" | tail -2; echo "exit=$?"
echo "--- NUMBA_CPU_NAME=generic"; NUMBA_CPU_NAME=generic $P -c "$T" 2>&1 | grep -vE "Warning|warn" | tail -2

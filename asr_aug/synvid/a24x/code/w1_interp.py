"""PLAN 7.24a W1: weight interpolation of two WiSE checkpoints. out = (1 - lam) * A + lam * B for floating tensors (incl.
BatchNorm running stats), integer tensors (num_batches_tracked) copied from A. Averaged in float32, stored in A's dtype.
usage: w1_interp.py A.pth B.pth lam out.pth"""
import sys
import torch
A = torch.load(sys.argv[1], map_location="cpu", weights_only=False); B = torch.load(sys.argv[2], map_location="cpu", weights_only=False)
lam = float(sys.argv[3]); assert set(A) == set(B), set(A) ^ set(B)
out = {k: (((1 - lam) * A[k].float() + lam * B[k].float()).to(A[k].dtype) if A[k].is_floating_point() else A[k].clone()) for k in A}
n_int = sum(not A[k].is_floating_point() for k in A); torch.save(out, sys.argv[4])
print(f"lam {lam}: {len(A) - n_int} float tensors interpolated, {n_int} integer tensors from A")

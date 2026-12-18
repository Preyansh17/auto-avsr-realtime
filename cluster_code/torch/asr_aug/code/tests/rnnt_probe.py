import torch
from nemo.collections.asr.losses.rnnt import RNNTLoss
B,T,U,V=2,20,5,10
loss=RNNTLoss(num_classes=V-1)
acts=torch.randn(B,T,U+1,V,device="cuda",requires_grad=True)
lab=torch.randint(0,V-1,(B,U),device="cuda")
l=loss(log_probs=acts.log_softmax(-1),targets=lab,input_lengths=torch.full((B,),T,device="cuda"),target_lengths=torch.full((B,),U,device="cuda"))
l.sum().backward(); print("RNNT_OK", float(l.sum()))

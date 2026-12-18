import sys,numpy as np,torch
sys.path.insert(0,"repo/src"); import ftdesc as F
tr=F.meta(); L=F.track_len()
keep=tr[tr.track.isin(["2025_bahrain","2025_spanish"])&(tr.fold>=0)].index[:400]
ds=F.Places(tr.loc[keep],L); ds.setup()
it=iter(ds)
for _ in range(3):
    x,tid,s=next(it); print(x.shape,tid.tolist()[:8],s[:8].numpy().round(1))
e=torch.nn.functional.normalize(torch.randn(len(x),16),dim=-1)
Lt=torch.tensor([L[t] for t in ds.tn])
print(F.loss_fn(e,tid,s,Lt[tid]))

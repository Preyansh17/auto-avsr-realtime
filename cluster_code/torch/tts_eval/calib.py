import sys, csv, glob, random, numpy as np
import prosody_metrics_v2 as pm
import librosa
R="/scratch/th3482/TORGO/runs/patient_higgs_whisper_20260702_072656"
real=[r["audio_path"] for r in csv.DictReader(open(R+"/manifests/real_manifest.csv"))]
syn=[r["audio_path"] for f in sorted(glob.glob(R+"/synthetic/metadata/*.csv")) for r in csv.DictReader(open(f))]
random.seed(1); real=random.sample(real,min(120,len(real))); syn=random.sample(syn,120)
def stats(path):
    wav=pm._load(path)
    rms=librosa.feature.rms(y=wav,frame_length=pm.FRAME,hop_length=pm.HOP)[0]; mask=pm._speech_mask(pm._db(rms))
    f0=pm._f0_track(wav); fin=np.isfinite(f0)
    S=np.abs(librosa.stft(wav,n_fft=pm.NFFT,hop_length=pm.HOP)); mel=librosa.feature.melspectrogram(S=S**2,sr=pm.SR,n_mels=40); lm=np.log(mel+1e-8)
    T=min(lm.shape[1],len(fin),len(mask))
    flux=np.sqrt(np.mean(np.diff(lm[:,:T],axis=1)**2,axis=0)); flux=np.concatenate([[flux[0]],flux]); flux=np.convolve(flux,np.ones(3)/3,mode="same")
    sv=fin[:T]&mask[:T]; med=np.median(flux[mask[:T]])
    out={"voiced_speech_frac":sv.mean()}
    for x in (0.5,0.7,0.85,1.0):
        runs=[n for _,n in pm._runs(sv&(flux<x*med))]
        out[f"maxrun_{x}"]=max(runs) if runs else 0
        out[f"frac25_{x}"]=sum(n for n in runs if n>=25)/max(1,sv.sum())
        out[f"frac20_{x}"]=sum(n for n in runs if n>=20)/max(1,sv.sum())
    # repetition: best similarity distribution
    import numpy as np2
    mfcc=librosa.feature.mfcc(S=lm*(10.0/np.log(10.0)),n_mfcc=13)[1:]
    Tm=min(mfcc.shape[1],len(mask)); n=Tm//5
    if n>=12:
        seg=mfcc[:,:n*5].reshape(mfcc.shape[0],n,5).mean(2); seg=(seg-seg.mean(1,keepdims=True))/(seg.std(1,keepdims=True)+1e-6)
        st=list(range(0,n-4+1,2)); v=np.stack([seg[:,s:s+4].ravel() for s in st]); v/=np.linalg.norm(v,axis=1,keepdims=True)+1e-9
        fm=mask[:n*5].reshape(n,5).mean(1)>0.8; valid=np.array([fm[s:s+4].all() for s in st]); sim=v@v.T; idx=np.arange(len(st))
        sim[np.abs(idx[:,None]-idx[None,:])<3]=-1; sim[:,~valid]=-1
        if valid.sum()>=4:
            best=sim[valid].max(1)
            for t in (0.5,0.6,0.7,0.8,0.85): out[f"rep_{t}"]=float(np.mean(best>=t))
            out["best_median"]=float(np.median(best))
    return out
import concurrent.futures as cf, multiprocessing as mp
def run(paths):
    with cf.ProcessPoolExecutor(14,mp_context=mp.get_context("spawn")) as ex: return list(ex.map(stats,paths))
if __name__=="__main__":
    for name,paths in (("real",real),("synthetic",syn)):
        rows=run(paths); keys=[k for k in rows[0] if all(k in r for r in rows)]
        print("\n==",name,"n=",len(rows))
        for k in keys:
            v=np.array([r[k] for r in rows],float); print(f"  {k:18s} mean {v.mean():.3f}  p50 {np.median(v):.3f}  p90 {np.percentile(v,90):.3f}  frac>0 {np.mean(v>0):.2f}")

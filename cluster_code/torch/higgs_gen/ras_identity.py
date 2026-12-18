import csv, glob, hashlib, os
G="/scratch/pa2753/gen_runs"
def files(v): return {os.path.basename(p):p for p in glob.glob(G+"/"+v+"/synthetic/audio/bingge/train/*.wav")}
a=files("R1_stitch5_s1"); b=files("S_ras_off"); c=files("S_temp13")
common=sorted(set(a)&set(b)); print("shared prompts default vs ras_off:", len(common))
same=sum(hashlib.md5(open(a[k],"rb").read()).hexdigest()==hashlib.md5(open(b[k],"rb").read()).hexdigest() for k in common)
print("byte-identical wavs default vs ras_off:", same, "of", len(common))
diff=sum(hashlib.md5(open(a[k],"rb").read()).hexdigest()!=hashlib.md5(open(c[k],"rb").read()).hexdigest() for k in common)
print("wavs that DIFFER default vs temp1.3 (sanity: settings do change output):", diff, "of", len(common))

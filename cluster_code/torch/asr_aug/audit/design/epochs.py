import re,glob,os,sys
def parse(f):
    t=open(f,errors="ignore").read()
    ev=[(float(m.group(2)),float(m.group(1))) for m in re.finditer(r"eval_wer.: ([0-9.]+).*?.epoch.: ([0-9.]+)\}",t)]
    host=re.search(r"host=(\S+)",t) or re.search(r"on (\S+)\.hpc",t)
    gpu=re.search(r"(NVIDIA [A-Z0-9 ]+)",t)
    steps=re.findall(r"(\d+)/(\d+) \[",t)
    tot=max([int(b) for a,b in steps]) if steps else None
    if not ev: return None
    best=min(ev,key=lambda x:(x[1],x[0]))
    return dict(host=host.group(1) if host else "?",n_ep=len(ev),best_ep=best[0],best_val=best[1],last_val=ev[-1][1],total_steps=tot)
for f in sys.argv[1:]:
    print(os.path.basename(f),parse(f))

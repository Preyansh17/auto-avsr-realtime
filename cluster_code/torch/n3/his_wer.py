import csv,sys
def ed(a,b):
    d=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        p,d[0]=d[0],i
        for j,y in enumerate(b,1): p,d[j]=d[j],min(d[j]+1,d[j-1]+1,p+(x!=y))
    return d[-1]
for f in sys.argv[1:]:
    r=list(csv.DictReader(open(f),delimiter="\t"))
    e=sum(ed(x["ref"].split(),x["hyp"].split()) for x in r); n=sum(len(x["ref"].split()) for x in r)
    print(f.split("seed")[-1].replace("/evaluation/"," "), len(r), round(100*e/n,2))

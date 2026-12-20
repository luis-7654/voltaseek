import re, sys, collections
F = ["embed","attn", "route", "experts", "wait", "combine", "tp", "residual", "head", "gap"]
G = collections.defaultdict(list)
for l in open(sys.argv[1], errors="replace"):
    if "ds4: gpu_trace" not in l: continue
    m = re.search(r"rows=(\d+)\+(\d+) .*?mode=(\S+).*?sync_ms=([\d.]+)", l)
    a,b,mode,s=int(m[1]),int(m[2]),m[3],float(m[4])
    d={"sync":s}
    for f in F:
        mm=re.search(r" %s=([\d.]+)/([\d.]+)/([\d.]+)/([\d.]+)"%f,l)
        d[f+"0"]=float(mm[3]); d[f+"1"]=float(mm[4])
    lo=int(sys.argv[2]) if len(sys.argv)>2 else 0
    key=(mode,a+b if a+b<10 else 10)
    G[key].append(d)
print("mode rows n sync | rank0: "+" ".join(F)+" sum | rank1 sum")
for k in sorted(G):
    v=G[k]; n=len(v)
    r0=[sum(x[f+"0"] for x in v)/n for f in F]; r1=[sum(x[f+"1"] for x in v)/n for f in F]
    print(k[0],k[1],n,"%.1f |"%(sum(x["sync"] for x in v)/n)," ".join("%.1f"%x for x in r0),"| %.1f"%sum(r0)," | ",
          " ".join("%.1f"%x for x in r1),"| %.1f"%sum(r1))

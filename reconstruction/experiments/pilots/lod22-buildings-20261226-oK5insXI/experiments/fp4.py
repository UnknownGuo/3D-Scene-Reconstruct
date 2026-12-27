from pathlib import Path
p=Path('src/footprints.py');s=p.read_text()
a=s.index('    def find(i,j):');b=s.index('    for i,j,z in seg:',a)
s=s[:a]+"""    # Optimize the entire 1-D profile. A short projection between two similar eaves
    # can be invisible to a single greedy split despite strong local support.
    guard=max(int(np.ceil(width)),3)
    n=len(y);sy=np.r_[0.,np.cumsum(y)];sy2=np.r_[0.,np.cumsum(y*y)]
    val=np.full(n+1,np.inf);val[0]=0.;prev=np.zeros(n+1,dtype=int)
    for j in range(guard,n+1):
        i=np.arange(j-guard+1)
        loss=sy2[j]-sy2[i]-(sy[j]-sy[i])**2/(j-i)
        candidate=val[i]+loss+threshold**2*guard*.68
        a=int(candidate.argmin());prev[j]=a;val[j]=candidate[a]
    seg=[];j=n
    while j:
        i=int(prev[j]);seg.insert(0,(i,j,float(np.median(y[i:j]))));j=i
    out=[]
"""+s[b:]
s=s.replace("Q=f32(Q.simplify(.006))","""trim=Q.simplify(max(.006,d*.9))
    Q=f32(trim if trim.distance(avoid)>d*.20 or avoid.is_empty else Q.simplify(.006))""")
p.write_text(s)

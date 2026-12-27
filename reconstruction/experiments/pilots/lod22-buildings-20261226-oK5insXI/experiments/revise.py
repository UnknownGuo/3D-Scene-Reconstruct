from pathlib import Path
p=Path('src/bays.py');s=p.read_text().replace('from rhythm import *','from rhythm import *\nimport rim')
s=s.replace('rim=[wid,cap],extent=[W,H]','rim=[wid,cap],sides=rim.infer(P,T,X),extent=[W,H]')
s=s.replace("wid,h=R['rim'];edge=sh.distance(P.exterior,sh.points(xy[:,:2]))<=wid\n    z[edge]=h;idx[edge]=-1","a,b,c,d=rim.limits(R);edge=(u<a)|(u>b)|(v<c)|(v>d)\n    z[edge]=rim.cap_height(R,u[edge],v[edge]);idx[edge]=-1")
p.write_text(s)
p=Path('src/support.py');s=p.read_text().replace("    # Near the perimeter", """    uv=local(T,xy)
    target=rim.smooth_edge(R,*uv.T,target.ravel()).reshape(shape)
    # Near the perimeter""").replace('prior,.09','prior,.84')
p.write_text(s)

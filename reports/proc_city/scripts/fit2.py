import json, sys, numpy as np
from PIL import Image
POSE, PHOTO, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
d=json.load(open(POSE)); B=json.load(open("buildings_split.json"))["buildings"]
K=d["K"]["A"]; fx,fy,cx,cy=K[0],K[1],K[2],K[3]; W,H=8192,5460
img=Image.open(PHOTO).convert("L"); imw,imh=img.size
a=np.asarray(img,float); gx=np.abs(np.diff(a,axis=1))[:-1,:]; gy=np.abs(np.diff(a,axis=0))[:,:-1]
grad=np.zeros_like(a); grad[:-1,:-1]=np.hypot(gx,gy); grad/=(np.percentile(grad,99)+1e-9)
pts=[];zs=[]
for b in B:
    p=np.array(b["poly"],float); lo,hi=p.min(0),p.max(0)
    for u in np.linspace(0.15,0.85,5):
        for v in np.linspace(0.15,0.85,5):
            pts.append([lo[0]+u*(hi[0]-lo[0]), lo[1]+v*(hi[1]-lo[1])]); zs.append(b["base_z"]+0.5*b["height"])
pts=np.array(pts); zs=np.array(zs)
fr=d["frames"][1]; R=np.array(fr["R"]); C=np.array(fr["C"])
def sc(q, z):
    X=np.column_stack([q,z]); pc=(X-C)@R.T
    ok=pc[:,2]>2
    if ok.sum()<200: return -1.0
    u=fx*pc[ok,0]/pc[ok,2]+cx; v=fy*pc[ok,1]/pc[ok,2]+cy
    su=u*imw/W; sv=v*imh/H
    inb=(su>=0)&(su<imw-1)&(sv>=0)&(sv<imh-1)
    if inb.sum()<200: return -1.0
    return float(grad[sv[inb].astype(int), su[inb].astype(int)].mean())*(0.3+0.7*inb.mean())
best=(0,0,0,0,0,0)
for swap in (True,):
    base=np.column_stack([pts[:,1],pts[:,0]]) if swap else pts.copy()
    for s in (0.9,1.0,1.1,1.25):
        for tx in range(-80,81,20):
            for ty in range(-80,81,20):
                q=base*s+[tx,ty]
                v=sc(q,zs)
                if v>best[0]: best=(v,s,tx,ty,swap,0)
    v0,s0,tx0,ty0,_,_=best
    for s in (s0*0.92, s0, s0*1.08):
        for tx in range(int(tx0)-15,int(tx0)+16,5):
            for ty in range(int(ty0)-15,int(ty0)+16,5):
                q=base*s+[tx,ty]; v=sc(q,zs)
                if v>best[0]: best=(v,s,tx,ty,swap,0)
print("BEST", best)
json.dump(dict(score=best[0],scale=best[1],tx=best[2],ty=best[3],swap=best[4]), open(OUT+".json","w"))

import json, numpy as np
from PIL import Image, ImageDraw
d=json.load(open("poses_pick.json")); B=json.load(open("buildings_split.json"))["buildings"]
K=d["K"]["A"]; fx,fy,cx,cy=K[0],K[1],K[2],K[3]; W,H=8192,5460
fr=d["frames"][1]; R=np.array(fr["R"]); C=np.array(fr["C"])
img=Image.open("ref/DJI_20260730085552_0765.png").convert("L"); imw,imh=img.size
a=np.asarray(img,float); gx=np.abs(np.diff(a,axis=1))[:-1,:]; gy=np.abs(np.diff(a,axis=0))[:,:-1]
grad=np.zeros_like(a); grad[:-1,:-1]=np.hypot(gx,gy); grad/=(np.percentile(grad,99)+1e-9)
def score(th_deg, tx, ty, minpolys=6):
    th=np.radians(th_deg); M=np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]])
    mask=Image.new("L",(imw,imh),0); dr=ImageDraw.Draw(mask); n=0
    for b in B:
        p=np.array(b["poly"],float); q=(M@p.T).T+[tx,ty]
        z=b["base_z"]+0.5*b["height"]
        X=np.column_stack([q,np.full(len(q),z)]); pc=(X-C)@R.T
        if (pc[:,2]<1).any(): continue
        u=fx*pc[:,0]/pc[:,2]+cx; v=fy*pc[:,1]/pc[:,2]+cy
        su=u*imw/W; sv=v*imh/H
        if (su<0).any() or (su>imw).any() or (sv<0).any() or (sv>imh).any(): continue
        dr.polygon([(float(x),float(y)) for x,y in zip(su,sv)],fill=255); n+=1
    if n < minpolys: return -1, n
    m=np.asarray(mask)>0
    return float(grad[m].mean()), n
best=(-1,None)
for th in (0,90,180,270):
    for tx in range(-150,151,10):
        for ty in range(-150,151,10):
            s,n=score(th,tx,ty)
            if s>best[0]: best=(s,(th,tx,ty,n))
print("BEST", best)
if best[1]:
    th,tx,ty,n=best[1]
    for dtx in range(-10,11,2):
        for dty in range(-10,11,2):
            s,nn=score(th,tx+dtx,ty+dty)
            if s>best[0]: best=(s,(th,tx+dtx,ty+dty,nn))
print("FINE", best)
json.dump(dict(score=best[0], theta=best[1][0], tx=best[1][1], ty=best[1][2], polys=best[1][3]), open("renders/scan2.json","w"))

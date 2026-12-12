import json, sys, numpy as np
from PIL import Image, ImageDraw
POSE, PHOTO, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
d=json.load(open(POSE)); B=json.load(open("buildings_split.json"))["buildings"]
K=d["K"]["A"]; fx,fy,cx,cy=K[0],K[1],K[2],K[3]; W,H=8192,5460
p0=json.load(open("chain.json")); Rc=np.array(p0["chain_R"],float); tc=np.array(p0["chain_t"],float)
img=Image.open(PHOTO).convert("L"); imw,imh=img.size
a=np.asarray(img,float); gx=np.abs(np.diff(a,axis=1))[:-1,:]; gy=np.abs(np.diff(a,axis=0))[:,:-1]
grad=np.zeros_like(a); grad[:-1,:-1]=np.hypot(gx,gy); grad/=(np.percentile(grad,99)+1e-9)
fr=d["frames"][1]; R=np.array(fr["R"],float); C=np.array(fr["C"],float)
variants={"raw":(R,C), "chain":(R@Rc, Rc.T@(C-tc))}
im=Image.open(PHOTO).convert("RGB"); dr=ImageDraw.Draw(im)
for tag,(RR,CC) in variants.items():
    mask=Image.new("L",(imw,imh),0); mdr=ImageDraw.Draw(mask); n=0
    for b in B:
        p=np.array(b["poly"],float)
        z=b["base_z"]+0.5*b["height"]
        X=np.column_stack([p,np.full(len(p),z)])
        pc=(X-CC)@RR.T
        if (pc[:,2]<1).any(): continue
        u=fx*pc[:,0]/pc[:,2]+cx; v=fy*pc[:,1]/pc[:,2]+cy
        su=u*imw/W; sv=v*imh/H
        if (su<0).any() or (su>imw).any() or (sv<0).any() or (sv>imh).any(): continue
        pts=[(float(x),float(y)) for x,y in zip(su,sv)]
        mdr.polygon(pts, fill=255)
        if tag=="chain": dr.polygon(pts, outline=(0,255,0), width=3)
        n+=1
    m=np.asarray(mask)>0
    sc=float(grad[m].mean()) if m.any() else 0.0
    print(f"{tag:6s} polys {n:2d} area {int(m.sum()):7d} mean-grad {sc:.3f}")
im.save(OUT, quality=90); print("wrote", OUT)

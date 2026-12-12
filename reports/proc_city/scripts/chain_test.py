"""Try the chain_R/chain_t similarity from poses_local.json when overlaying."""
import json, sys
import numpy as np
from PIL import Image, ImageDraw
POSE, PHOTO, OUT, PLY = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
d = json.load(open(POSE)); K = d["K"]["A"]; fx,fy,cx,cy = K[0],K[1],K[2],K[3]
W,H = 8192,5460
fr = d["frames"][1]; R = np.array(fr["R"],float); C = np.array(fr["C"],float)
# chain from the original file
p0 = json.load(open("/tmp/chain.json"))
Rc = np.array(p0["chain_R"],float); tc = np.array(p0["chain_t"],float)
C2 = Rc.T @ (C - tc); R2 = R @ Rc
def read_ply(path, maxv):
    with open(path,"rb") as f:
        head=[]
        while True:
            l=f.readline(); head.append(l)
            if b"end_header" in l: break
        n=0; fmt=b"binary_little_endian"
        for l in head:
            if l.startswith(b"element vertex"): n=int(l.split()[-1])
            if l.startswith(b"format"): fmt=l.split()[1]
        n=min(n,maxv)
        V = np.array([list(map(float,f.readline().split()[:3])) for _ in range(n)]) if fmt==b"ascii" else np.frombuffer(f.read(n*12),np.float32).reshape(n,3)
    return V.astype(np.float64)
V = read_ply(PLY, 60000)
im = Image.open(PHOTO).convert("RGB"); s = im.width/W; dr = ImageDraw.Draw(im)
for tag, RR, CC, col in (("raw", R, C, (255,0,0)), ("chain", R2, C2, (0,255,0))):
    pc = (V - CC) @ RR.T
    ok = pc[:,2] > 2
    u = fx*pc[ok,0]/pc[ok,2]+cx; v = fy*pc[ok,1]/pc[ok,2]+cy
    inb = (u>=0)&(u<W)&(v>=0)&(v<H)
    print(tag, "in image", int(inb.sum()))
    for x,y in zip((u[inb]*s)[:9000], (v[inb]*s)[:9000]):
        dr.point((int(x),int(y)), fill=col)
im.save(OUT, quality=90); print("wrote", OUT)

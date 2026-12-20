"""Visualize registered, modelling-only views of fixed or diagnostic locations."""
from basis import *
from PIL import ImageDraw,ImageFont
def crops(site,locations,name,shape=(286,196),ncols=4):
    root,_,_,dp,fs=sources(site);o,dims=properties(rect(site))
    g,p,a=inputs(site)
    W,H=shape
    board=Image.new('RGB',(ncols*W,len(locations)*H),'#15202c')
    for j,(tag,u,v) in enumerate(locations):
        ij=(dims[0]-1-v,u)
        z=next((float(m[ij]) for m in [p['z'],a['dtm']] if np.isfinite(m[ij])),float(p['grade'][ij]))
        xyz=np.r_[o+np.array([u+.5,dims[0]-.5-v])*.5,z]
        allq=[]
        for i,(n,f) in enumerate(fs.items()):
            uv,dep,ok=project(xyz[None],f)
            if not ok[0]:continue
            x,y=np.floor(uv[0]).astype(int);w,h=f[-2:]
            if min(x,w-x,y,h-y)<24:continue
            depth0=depth(dp/(n+'.geometric.bin'))[y,x]
            vis=float(depth0-dep[0]) if depth0 else None
            if vis is not None and vis<-.9:continue
            vec=f[2]-xyz;slope=vec[2]/np.linalg.norm(vec)
            merit=slope+(.3 if vis is not None and abs(vis)<.5 else 0)
            allq.append([merit,i,n,x,y,vec,vis])
        for col in range(ncols):
            if not allq:break
            order=max(range(len(allq)),key=lambda jj:allq[jj][0]);score,i,n,x,y,vec,dh=allq.pop(order)
            im=Image.open(root/'images'/n)
            patch=im.crop((x-W//2,y-H//2,x+W//2,y+H//2)).convert('RGB')
            draw=ImageDraw.Draw(patch)
            draw.ellipse((W//2-6,H//2-6,W//2+6,H//2+6),outline='#7affec',width=2)
            draw.text((5,5),f'{tag}  {i}   '+(f'{dh:+.2f}m' if dh is not None else '-'),fill='white',stroke_width=1,stroke_fill='black',font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',13))
            board.paste(patch,(W*col,H*j))
            for q in allq:
                theta=np.arccos(np.clip(q[5]@vec/np.linalg.norm(vec)/np.linalg.norm(q[5]),-1,1))
                q[0]-=.5*max(0,1-theta/.52)
    board.save(target(site)/(name+'.webp'),quality=94)
if __name__=='__main__':
    review=load(P/'configs/v5/review.json')
    for s in sites:
        loc=[]
        for key,tag in [('primary','H'),('road','R'),('water_review','W'),('pond_area','P')]:
            loc.extend([(tag+str(j+1),x,y) for j,(x,y) in enumerate(review[s].get(key,[]))])
        if loc:crops(s,loc,'landmarks')

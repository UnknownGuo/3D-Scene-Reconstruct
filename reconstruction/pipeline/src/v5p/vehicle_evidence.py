"""Inspect free space and roof support in modeling views independently of detector boxes."""
from basis import *
from transport import pavement
from cars import rot
from PIL import ImageDraw,ImageFont
def examine(s):
    out=target(s);src=baseline(s)
    g,p,a=inputs(s);d,mp,_,dp,fs=sources(s);o,shape=properties(rect(s));n=len(fs)
    center=[];floor=[];rim=[];stats=[];centers=[]
    models=load(P/'assets/vehicles/library.json')['choices']
    veh=load(out/'vehicles.pose.json')
    if not veh:
        save(out/'clearance.json',[]);return
    coords=np.array([[u,v] for u in [-.23,-.12,0.,.12,.23] for v in [-.19,0.,.19]])
    roof_index=[]
    for q in veh:
        c=np.array(q['center'])
        yaw=np.radians(q['yaw']);fit=pavement(a,c)
        if fit is None:fit=np.array([0.,0.,q['bottom']])
        L,W,H=models[q['template']]['dims']
        delta=coords*np.array([L,W])@rot(yaw).T
        basez=delta@fit[:2]+fit[2]
        pts=np.c_[c+o+delta,basez];floor.append(pts);center.append(pts+[0.,0.,.72])
        roof_index.append(np.r_[o+c,fit[2]+min(H,1.45)])
        i,j=np.floor(c[::-1]*2).astype(int)
        y,x=np.mgrid[max(i-7,0):min(shape[0],i+8),max(j-7,0):min(shape[1],j+8)]
        uv=np.stack([x*.5+.25,y*.5+.25],axis=2)-c
        rel=uv@rot(yaw);use=(abs(rel[:,:,0])<.34*L)&(abs(rel[:,:,1])<.34*W)&p['good'][y,x]
        dz=p['z'][y,x]-fit[2]-uv@fit[:2];dz=dz[use]
        stats.append(dict(id=q['id'],fit=fit,views=q['views'],raised=q['raised'],n=len(dz),z=quant(dz),roof_hits=int(((dz>.80)&(dz<3.8)).sum()),clear_hits=int((dz<.5).sum()),positive=[],open=[],all_open=[],images=[]))
    points=np.array(center).reshape(-1,3)
    roof_index=np.array(roof_index)
    for j,(name,f) in enumerate(fs.items()):
        uv,t,ok=project(points,f)
        good=np.flatnonzero(ok);x,y=uv[good].astype(int).T
        D=depth(dp/(name+'.geometric.bin'));obs=D[y,x];r=np.full(len(t),np.nan);r[good]=np.where(obs>0,obs-t[good],np.nan)
        r=r.reshape(len(veh),-1)
        uv0,dep,ok0=project(roof_index,f)
        slopes=(f[2][2]-roof_index[:,2])/np.linalg.norm(f[2]-roof_index,axis=1)
        for k,q in enumerate(veh):
            if not ok0[k] or slopes[k]<.58:continue
            u,v=uv0[k]
            if min(u,v,f[-2]-u,f[-1]-v)<12:continue
            hit=r[k]
            agree=int(((hit<-.18)&(hit>-2.6)).sum());negative=int((hit>.32).sum())
            if agree>=5:stats[k]['positive'].append(j)
            if negative>=7:stats[k]['open'].append(j)
            if negative>=12:stats[k]['all_open'].append(j)
            base=slopes[k]+.04*(agree+negative)+.12*(name in q['frames'])
            stats[k]['images'].append([j,float(base),int(u),int(v),agree,negative])
    save(out/'clearance.json',stats)
    print(s,'open rays',[(v['id'],len(v['open']),len(v['positive']),v['roof_hits'],v['clear_hits']) for v in stats if len(v['open'])>=2],flush=True)
    make_sheet(s,veh,stats,fs,d)
def make_sheet(s,veh,stats,fs,d):
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',12)
    W,H=150,108;cols=7
    sheets=[Image.new('RGB',(W*cols,H*((len(veh)+cols-1)//cols)),'#101a25') for _ in range(2)]
    byframe=defaultdict(list)
    for k,q in enumerate(stats):
        options=sorted(q['images'],key=lambda item:-item[1])
        if not options:continue
        primary=options[0]
        alt=[item for item in options if item[0]!=primary[0] and abs(item[0]-primary[0])>=3]
        for b,row in enumerate([primary]+alt[:1]):
            j,_,u,v,agree,neg=row
            byframe[j].append((k,q['id'],b,u,v))
    for j,cases in byframe.items():
        im=Image.open(d/'images'/list(fs)[j])
        for k,key,b,x,y in cases:
            patch=im.crop((x-W//2,y-H//2,x+W//2,y+H//2)).convert('RGB')
            draw=ImageDraw.Draw(patch)
            draw.text((4,3),key,fill='#ffcb62' if veh[k]['status']=='candidate' else 'white',stroke_width=1,stroke_fill='black',font=font)
            draw.ellipse((W//2-4,H//2-4,W//2+4,H//2+4),outline='#4bffee',width=1)
            sheets[b].paste(patch,(W*(k%cols),H*(k//cols)))
    for i,im in enumerate(sheets):
        im.save(target(s)/('cars'+str(i)+'.webp'),quality=94)
if __name__=='__main__':
    for s in get_sites():examine(s)

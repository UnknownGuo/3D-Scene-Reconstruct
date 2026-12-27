"""Predefined fixed samples: fused points and model-independent depth tiles, no test imagery."""
from proofs import *
from scipy.spatial import cKDTree
from itertools import product
def label(n):
    return 'review' if hashlib.sha256(('cover-v1|'+n).encode()).digest()[0]<64 else 'primary'
def camera_list(box,cams):
    # Match upstream deterministic split by name; maximize coverage, resolution
    # and angular spread against an unchanged reference box before seeing any trial.
    low,high=box;d=high-low;center=(high+low)/2
    corners=np.array(list(product(*zip(low-np.r_[.75,.75,.4],high+np.r_[.75,.75,4.5]))))
    probe=low+np.array(list(product([.12,.37,.63,.88],[.12,.37,.63,.88],[.45,.91])))*d
    pick=[];views=defaultdict(list)
    for i,c in enumerate(cams):
        ray=np.asarray(c['C'])-center;length=np.linalg.norm(ray);nav=ray/length
        uv,z=proj(probe,c)
        h,w=c['shape'];usable=(z>1)&(uv[:,0]>=3)&(uv[:,1]>=3)&(uv[:,0]<w-3)&(uv[:,1]<h-3)
        if usable.sum()<3:continue
        pix,zz=proj(corners,c);a,b=(np.floor(pix.min(0)),np.ceil(pix.max(0)))
        x,y=np.clip(a.astype(int),1,[w-2,h-2])
        r,s=np.clip(b.astype(int),1,[w-2,h-2])
        if r-x<6 or s-y<6:continue
        scale=float(c['K'][0][0]/max(np.median(z[usable]),1.))
        # Same samples for every candidate. No depth or semantic score in the choice.
        views[label(c['name'])].append((i,nav,scale,usable,(int(x),int(y),int(r),int(s))))
    for role,jmax in [('primary',14),('review',5)]:
        selected=[];h=np.zeros(len(probe));pool=views[role]
        while pool and len(selected)<jmax:
            def merit(v):
                i,nav,pix,vis,crop=v
                diversity=min([np.linalg.norm(nav-q)for q in selected]or [1.])
                return (vis/(.45+h)).mean()**.7*min(80.,pix)**.6*(.25+min(1.,diversity*3.))
            j=max(range(len(pool)),key=lambda x:merit(pool[x]))
            i,nav,pixels,visible,crop=pool.pop(j)
            selected.append(nav);h+=visible
            x,y,r,s=crop
            stride=max(1,int(np.ceil(np.sqrt((r+1-x)*(s+1-y)/15000.))))
            pick.append(dict(i=i,role=role,box=crop,stride=stride,ppm=pixels,orientation=nav))
    return pick
def voxels(site,k,step=.24):
    with np.load(M/'obs'/site/(k+'.npz'))as z:p0=z['p'].astype(float)
    if not len(p0):return np.empty((0,3)),np.empty((0,3)),np.empty(0),np.empty(0,dtype=bool)
    # Voxel centroids and local principal directions. Equal weight per occupied volume.
    g=np.floor(p0/step).astype('i8');g-=g.min(0)
    r=g.max(0)+1;keys=g@[1,r[0],r[0]*r[1]]
    uniq,i,c=np.unique(keys,return_inverse=True,return_counts=True)
    p=np.array([np.bincount(i.ravel(),weights=x)/c for x in p0.T]).T
    if len(p)>65000:
        ii=np.random.default_rng(871).choice(len(p),size=65000,replace=False);p=p[ii];c=c[ii]
    n=np.zeros_like(p);ok=np.zeros(len(p),bool)
    if len(p)>8:
        dist,index=cKDTree(p).query(p,k=9,workers=1)
        v=p[index];v-=v.mean(1,keepdims=True)
        w,R=np.linalg.eigh(v.transpose(0,2,1)@v)
        n=R[:,:,0]
        ok=(dist[:,8]<1.15)&(w[:,0]<.25*w[:,1])&(w[:,1]>.09*w[:,2])
    return p,n,c,ok
def read_depth(c):
    import hashlib
    need(c['role']=='modeling','non-model frame')
    buf=Path(c['path']).read_bytes()
    need(hashlib.sha256(buf).hexdigest()==c['sha256'],'depth digest')
    h,w=c['shape'];prefix=('%s&%s&1&'%(w,h)).encode()
    need(buf.startswith(prefix),'unregistered camera size')
    return np.frombuffer(buf,dtype='<f4',offset=len(prefix)).reshape(h,w)
def stable(D,x,y):
    z=D[y,x]
    ok=np.zeros(len(z),'u1')
    for i,j in product(range(-1,2),repeat=2):
        a=D[y+j,x+i]
        ok+=np.isfinite(a)&(a>1)&(abs(a-z)<.4)
    return np.isfinite(z)&(z>1)&(ok>=4)
def chip(entry,c,D):
    x,y,r,s=entry['box'];step=entry['stride']
    xx,yy=np.meshgrid(np.arange(x,r+1,step),np.arange(y,s+1,step))
    z=D[yy,xx].copy();mask=stable(D,xx.reshape(-1),yy.reshape(-1)).reshape(z.shape)
    z[~mask]=np.nan;return z
def point_tags(c,D,p):
    if not len(p):return np.zeros(0,'f4')
    uv,z=proj(p,c);x,y=np.rint(uv.T).astype('i8')
    h,w=D.shape;m=np.flatnonzero((z>1)&(x>0)&(y>0)&(x<w-1)&(y<h-1))
    valid=m[stable(D,x[m],y[m])]
    out=np.full(len(p),np.nan,'f4');out[valid]=D[y[valid],x[valid]]-z[valid]
    return out
def per_site(site,root):
    obs=M/'obs'/site
    conf=load(obs/'ready.json');cams=load(obs/'cameras.json')
    if conf['n']:need(sha(obs/'cameras.json')==conf['cameras_sha'],'cameras')
    folder=root/site;folder.mkdir(parents=True,exist_ok=True)
    objects=load(M/'base'/site/'ready.json')['objects']
    selected={};jobs=defaultdict(list)
    for o in objects:
        if o['kind']!='building':continue
        k=o['id'];rows=camera_list(np.asarray(o['bbox']),cams)
        sel=selected[k]=dict(id=k,pick=rows,n_views=len(rows),n_all=len(cams),bbox=o['bbox'])
        for j,item in enumerate(rows):jobs[item['i']].append((k,j,item))
    save(folder/'fixed.json',dict(site=site,selected=selected,depth_level='model only',views=len(jobs)))
    print(site,'objects',len(selected),'frames',len(jobs),flush=True)
    if not selected:save(folder/'ready.json',dict(n=0,frames=0));return
    cache={}
    for k,sel in selected.items():
        p,n,count,ok=voxels(site,k)
        cache[k]=dict(p=p.astype('f4'),n=n.astype('f4'),count=count.astype('i4'),normal_ok=ok)
    for i in sorted(jobs):
        c=cams[i];D=read_depth(c)
        for k,j,item in jobs[i]:
            ch=cache[k]
            ch['z%d'%j]=chip(item,c,D)
            ch['d%d'%j]=point_tags(c,D,ch['p'])
    out={}
    for k,sel in selected.items():
        ch=cache.pop(k);p=folder/(k+'.npz')
        np.savez(p,**ch)
        out[k]=dict(sha=sha(p),points=len(ch['p']),rays=sum(int(np.isfinite(ch['z%d'%j]).sum())for j in range(sel['n_views'])))
    save(folder/'ready.json',dict(n=len(selected),frames=len(jobs),objects=out,selection_sha=sha(folder/'fixed.json')))
    print(site,'fixed points/rays',sum(v['points']for v in out.values()),sum(v['rays']for v in out.values()),flush=True)
if __name__=='__main__':
    root=M/sys.argv[1]
    for s in SITES:
        if not(root/s/'ready.json').exists():per_site(s,root)

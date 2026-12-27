"""Freeze diagnostic rays before testing terrain. Only registered modelling depth is read.
The ray interval never includes the depth uncertainty at its endpoint. The target roster
is kept separately even when occlusion or depth dropout prevents testing.
"""
from core import *
from observations import Survey,depth,unproject
from exchange import read
import argparse,sys
sys.path.insert(0,str(P/'terrain'))
from sampler import Terrain
kind=('background','wheel','wall_foot')
def references(site,bdir,cdir):
    ground=Terrain(site);keys=[];coords=[];labels=[];used={}
    c=load(cdir/f'{site}_cars.json')
    used['car_assembly']=sha(cdir/f'{site}_cars.json')
    for name,e in c['cars'].items():
        contacts=np.array(e['contacts'])
        # Reference the visible lower tyre side. The contact itself is also tested mechanically.
        for i,a in enumerate(contacts):
            coords.append(a+[0.,0.,.14]);keys.append(f'{name}-{i+1}');labels.append(1)
    for path in sorted((bdir/site).glob('*.npz')):
        obj=read(path,coded=True)
        if obj['kind']!='building':continue
        used[obj['oid']]=sha(path)
        ids=[int(k) for k,n in obj['meta']['group_names'].items()if n.startswith('base')]
        faces=obj['f'][np.isin(obj['groups'],ids)]
        if not len(faces):continue
        v=obj['v'];e=np.stack([faces,np.roll(faces,-1,axis=1)],2).reshape(-1,2)
        e,n=np.unique(np.sort(e,axis=1),axis=0,return_counts=True)
        pieces=v[e[n==1],:2];d=np.linalg.norm(pieces[:,0]-pieces[:,1],axis=1)
        count=np.where(d>1e-4,np.ceil(d/.75),0).astype(int)
        if not count.sum():continue
        i=np.repeat(np.arange(len(d)),count)
        u=(np.arange(len(i))-np.repeat(np.cumsum(count)-count,count)+.5)/count[i]
        xy=pieces[i,0]+u[:,None]*(pieces[i,1]-pieces[i,0])
        # Keep a fixed set of base wall samples; the tested ground mesh never supplies a depth measurement.
        z=ground(xy);q=np.c_[xy,z+.25];q=q[np.isfinite(z)]
        q=q[np.sort(np.unique(np.round(q*5).astype(np.int64),axis=0,return_index=True)[1])]
        keys+=[obj['oid']]*len(q);labels+=[2]*len(q);coords.extend(q)
    used['reference_ground']=ground.version
    return np.asarray(coords).reshape(-1,3),np.asarray(labels,'u1'),keys,used
def agree(dep,u,v):
    cen=dep[v,u]
    n=np.zeros(len(v),'u1')
    for i in (-1,0,1):
        for j in (-1,0,1):
            a=dep[v+i,u+j];n+=np.isfinite(a)&(a>0)&(abs(a-cen)<=np.maximum(.12,.002*cen))
    return (cen>1)&np.isfinite(cen)&(n>=6)
def stable_points(dep,cam,coords):
    p=(coords-cam['C'])@cam['R'].T
    uv=(p@cam['K'].T)[:,:2]/np.maximum(p[:,2:],1.e-7)
    h,w=cam['shape'];ids=np.flatnonzero((p[:,2]>1.)&(uv[:,0]>=1)&(uv[:,0]<w-1)&(uv[:,1]>=1)&(uv[:,1]<h-1))
    u,v=np.floor(uv[ids]).astype(int).T
    z=dep[v,u];err=z-p[ids,2]
    valid=agree(dep,u,v)
    good=valid&(np.abs(err)<=np.maximum(.20,.0025*z))
    return ids,valid,ids[good],z[good],err[good]
def collect(site,bdir,cdir,dest,step):
    dest.mkdir(exist_ok=True,parents=True)
    meta=dest/'rays.json'
    if meta.exists():raise FileExistsError('ray set is already sealed')
    pts,labels,keys,inputs=references(site,bdir,cdir)
    save(dest/'targets.json',dict(site=site,xyz=pts,labels=labels,keys=keys,sources=inputs))
    camera=Survey(site).cameras()
    count=np.zeros((len(pts),3),np.int32)
    dtype=np.dtype([('pos','<f4',3),('camera','<i4'),('kind','u1'),('target','<i4'),('z_error','<f4'),('margin','<f4')])
    q=dest/'rays.bin'
    stats=np.zeros((len(camera),5),np.int64)
    with q.open('wb')as f:
        for ic,cam in enumerate(camera):
            req(cam['sequence']==ic and cam['role']=='modeling','unknown camera')
            d=depth(cam);h,w=d.shape
            # A repeatable stride on the native, distortion-corrected raster.
            v,u=np.mgrid[step//2:h-1:step,step//2:w-1:step].reshape(2,-1)
            valid=agree(d,u,v)
            rays,_=unproject(cam,np.c_[u[valid]+.5,v[valid]+.5],d[v[valid],u[valid]])
            ids,ok,targets,z,err=stable_points(d,cam,pts)
            count[ids,0]+=1;count[ids[ok],1]+=1;count[targets,2]+=1
            n=len(rays.hits);m=len(targets)
            a=np.zeros(n+m,dtype=dtype);a['pos'][:n]=rays.hits;a['camera']=ic
            a['target'][:n]=-1
            a['pos'][n:]=pts[targets];a['kind'][n:]=labels[targets];a['target'][n:]=targets;a['z_error'][n:]=err
            # In range along the ray, not vertical distance. Do not treat a near-hit as a blockage.
            a['margin']=np.maximum(.30,.003*np.linalg.norm(a['pos']-cam['C'],axis=1))
            a.tofile(f)
            stats[ic]=[len(u),n,len(ids),int(ok.sum()),m]
            if ic%100==0:print(site,ic,'/',len(camera),int(stats[:,1].sum()),int(stats[:,4].sum()),flush=True)
    np.savez(dest/'support.npz',count=count,camera=np.stack([u['C']for u in camera]),stats=stats)
    groups={}
    for k in (1,2):
        t=count[labels==k];groups[kind[k]]=dict(total=len(t),in_frame=int((t[:,0]>0).sum()),valid=int((t[:,1]>0).sum()),
                   measured=int((t[:,2]>0).sum()),multi=int((t[:,2]>=2).sum()),rays=int(t[:,2].sum()))
    R=dict(site=site,step_px=step,background_probes=int(stats[:,0].sum()),background_stable=int(stats[:,1].sum()),groups=groups,kind=kind,dtype=dtype.descr,views=len(camera),
       rays_sha=sha(q),support=sha(dest/'support.npz'),targets=sha(dest/'targets.json'),code=sha(__file__),depths=[c['sha256']for c in camera])
    save(meta,R)
    print('RAYS',site,R['background_stable'],groups)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('out',type=Path);ap.add_argument('sites',nargs='+',choices=list(sites))
    ap.add_argument('--base',type=Path,default=P/'buildings/finalfit/base');ap.add_argument('--car',type=Path,default=P/'objects/stage/qa')
    ap.add_argument('--step',type=int,default=16)
    args=ap.parse_args()
    for s0 in args.sites:collect(s0,args.base,args.car,args.out/s0,args.step)

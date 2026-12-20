"""Fit coarse crown volumes on 0.5 m cells, preserving lateral gaps and stems.
No new vegetation IDs or unsupported roots. Retain a radial fit for sparse groups."""
from clockwork import *
from common import Scene,Grid,decode,groupfile
from space import Evidence
from scipy import ndimage as nd
from skimage.measure import marching_cubes
import open3d as od
from scipy.spatial import cKDTree
import time
def compress(v,f,num):
    mesh=od.geometry.TriangleMesh(od.utility.Vector3dVector(v),od.utility.Vector3iVector(f))
    m=mesh.simplify_quadric_decimation(num,maximum_error=.14)
    m.remove_degenerate_triangles();m.remove_unreferenced_vertices()
    if not m.is_edge_manifold(allow_boundary_edges=False) or not m.is_vertex_manifold():
        return v,f
    return np.asarray(m.vertices).copy(),np.asarray(m.triangles).copy()
from envelope import envelope
def shell(p,g,sp,stems,bad,original=None,conservative=False):
    # 3D voxel confidence and the measured crown-section envelope.
    stem=np.array([[*t['xy'],t['z']] for t in stems])
    lo=np.array([t['low'] for t in stems])
    high=np.array([t['high'] for t in stems])
    near=cKDTree(stem[:,:2]).query(p[:,:2])[1]
    use=(p[:,2]-stem[near,2]>np.maximum(1.10,lo[near]-1.1))&(p[:,2]-stem[near,2]<high[near]+.85)
    p=p[use]
    if len(p)<70:return
    p=p[np.linalg.norm(p[:,:2]-stem[near[use],:2],axis=1)<12]
    if len(p)<70:return
    step=np.array([g.s,g.s,.5]);orig=np.r_[g.origin,0]
    rc=np.floor((p-orig)/step).astype(int)
    mi=rc.min(0)-4;sz=rc.max(0)-mi+5
    if sz.prod()>1200000:return
    q=np.zeros(sz,'f');np.add.at(q,tuple((rc-mi).T),1)
    pts=(np.indices(sz).reshape(3,-1).T+mi+.5)*step+orig
    a,b,d,e=sp.at(pts).T
    free=((b>np.maximum(4,3*a))&(d>=2)&(e>=2)).reshape(sz)
    blocked=g.value(bad,pts[:,:2],True).reshape(sz)
    stable=((a>=5)&(a>=2*b)).reshape(sz)
    confidence=np.clip(np.log1p(q)*.55,.0,1.)
    confidence[free]*=.15
    # Surface observations are often concentrated near the top of a canopy. Average
    # within the same neighbourhood, never close a repeatedly visible gap.
    weight=nd.gaussian_filter(confidence,(.90,.90,.80))
    zlo=np.where(q>=2,np.arange(sz[2]),1e4).min(2)
    zhi=np.where(q>=2,np.arange(sz[2]),-1).max(2)
    zlo=nd.minimum_filter(zlo,3)
    zhi=nd.maximum_filter(zhi,3)
    inside=(np.arange(sz[2])>=zlo[...,None])&(np.arange(sz[2])<=zhi[...,None])
    core=np.clip(1.9*weight+.27*confidence+.13*inside,0,1)
    core[free]*=.14
    core[blocked]=0
    vol=nd.gaussian_filter(core,.58)
    vol[blocked]=0
    vol[free]*=.63
    limit=.209
    if original is not None:
        margin=envelope(pts,original).reshape(sz)
        # Consider the envelope a prior, never grow into repeatedly observed free space.
        shell=np.clip((margin+.45)/.72,0,1)
        fit=nd.gaussian_filter(np.where(free,.0,shell),.65)
        vol=np.minimum(vol*.87+.27*fit, .42*shell+.175*stable)
        vol[free]*=.40
        vol[blocked]=0
    if conservative and original is not None:
        # Only strong multi-angle free-space evidence may remove boundary volume.
        veto=((a*2.5+1<=b)&(b>=4)&(d>=2)&(e>=2)).reshape(sz)
        edge=(margin<.4)
        vol[veto&edge]=np.minimum(vol[veto&edge],.030)
        vol[(margin<0)&~stable]=0
    # Keep a broad lobe near each presumptive trunk; do not join different layers across a free corridor.
    mask=vol>limit
    lab,n=nd.label(mask)
    if not n:return
    cnt=np.bincount(lab.ravel());v0=np.where(cnt>=max(8,min(30,.026*cnt[1:].max())))[0];v0=v0[v0>0]
    if not len(v0):return
    vol[(lab>0)&~np.isin(lab,v0)]=0
    present=(vol>limit)
    if np.count_nonzero(present)<16:return
    box=np.argwhere(present)
    at=(box+mi+.5)*step+orig
    # Keep the previous representation if a lobe would detach completely from its trunk.
    centers=np.c_[stem[:,:2],stem[:,2]+lo+(high-lo)*.48]
    if np.max(cKDTree(at).query(centers)[0])>2.15:return
    if np.mean((q>0)&stable)>0 and ((q>0)&stable&present).sum()<.58*((q>0)&stable).sum():return
    v,f,_,_=marching_cubes(vol,level=limit,spacing=step,gradient_direction='ascent',allow_degenerate=False)
    v=v.astype('f8')+(mi+.5)*step+orig
    v,f=compress(v,f,196*len(stems))
    a,b,c=v[f].transpose(1,0,2)
    volume=np.sum(np.cross(b-a,c-a)*a)/6.
    if volume<0:f=f[:,[0,2,1]]
    if abs(volume)<1:return
    return v,f,abs(volume)
def build(dest,restrict=False,conservative=False):
    s=Scene();s.work=V/'review/crownB';g=Grid(ev['grid']);sp=Evidence()
    bad=np.load(before/'ground.npz')['building']|~np.load(before/'base.npz')['valid']
    a=dict(np.load(before/'zones.npz'));p=np.load(before/'leaf.npz')['p']
    src=Scene();src.work=before;orig={m["id"]:v for m,v,f,x in decode(src,"trees")}
    out=[];change=0;t0=time.time()
    for j,(meta,v,f,part) in enumerate(decode(s,'trees')):
        m={k:t for k,t in meta.items() if k not in ('v0','nv','f0','nf')}
        i=m['zone'];index=a['order'][a['end'][i-1]:a['end'][i]]
        ans=shell(p[index],g,sp,m['stems'],bad,orig[m['id']] if restrict else None,conservative)
        m['shape']='radial_train'
        if ans:
            u,t,vol=ans
            lines=part>0
            relab=np.cumsum(lines)-1
            fs=relab[f[lines[f].all(1)]]+len(u)
            y=v[lines].copy()
            # Pull the very ends of trunk/branches inside the observed crown.
            kd=cKDTree(u);tmp=y.reshape(-1,62,3)
            for off,n in [(0,8),(34,6),(48,6)]:
                tip=off+3*n if off==0 else off+n
                rays=tmp[:,tip:tip+n]
                dst,ix=kd.query(rays.mean(1))
                delta=u[ix]-rays.mean(1)
                good=(dst>.44)&(dst<2.3)
                delta[~good]=0
                delta[:,2]=np.clip(delta[:,2],-.55,.88)
                delta[:,:2]=np.clip(delta[:,:2],-.52,.52)
                rays+=delta[:,None,:]
                tmp[:,tip+n+1]+=delta
            v=np.vstack([u,y]);f=np.vstack([t,fs]);part=np.r_[np.zeros(len(u),'u1'),part[lines]]
            change+=1;m['shape']='occupied_train';m['proxy_volume']=vol
        out.append((m,v,f,part))
        if (j+1)%125==0:print(j+1,change,'t',round(time.time()-t0,1),flush=True)
    s.work=dest;dest.mkdir(exist_ok=True,parents=True)
    groupfile(s,'trees',out);print('total',len(out),'changed',change,round(time.time()-t0,1))
if __name__=='__main__':
    import sys
    fit=sys.argv[1] if len(sys.argv)>1 else 'crownD'
    build(V/'review'/fit,fit!='crownC',fit=='crownE')

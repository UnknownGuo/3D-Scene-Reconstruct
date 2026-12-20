"""Compare volume containment against the first coarse measured boundary.
Only the solid volume of crowns is considered. Keep the earlier lobe if evidence
or mesh quality would be lost. Stems, clearances and source positions stay fixed."""
from clockwork import *
from common import Scene,decode,groupfile
from collections import Counter
import manifold3d as mm,sys
def convert(v,tri):
    u,j=np.unique(tri.reshape(-1),return_inverse=True)
    return mm.Manifold(mm.Mesh(np.array(v[u],dtype='f',order='C'),np.array(j.reshape((-1,3)),dtype='u4',order='C')))
def exact(old,new):
    a,v0,t0,p0=old;m,v,f,part=new
    origin=v.mean(0).astype('f8')
    select=part==0;tf=f[select[f].all(1)]
    solid=convert(v-origin,tf)
    base=t0[(p0[t0]==0).all(1)]
    if solid.is_empty() or solid.volume()<.75:return None,'bad'
    ref=None
    for i in range(a['stem_count']):
        piece=base[base[:,0]//148==i]
        assert len(piece)>0
        model=convert(v0-origin,piece)
        if model.is_empty():return None,'no_original'
        ref=model if ref is None else ref+model
    fresh=solid^ref
    if fresh.is_empty():return None,'empty'
    if fresh.volume()<.69*solid.volume():return None,'keep'
    if fresh.volume()>.998*solid.volume():return None,'similar'
    items=[s for s in fresh.decompose() if s.volume()>.18]
    if not items:return None,'empty'
    result=items[0]
    for p in items[1:]:result+=p
    # Simplify only at centimetre precision, then validate the triangles in exported float32 coordinates.
    final=result.simplify(.032)
    d=final.to_mesh();u=(np.array(d.vert_properties,dtype='f8')[:,:3]+origin).astype('f')
    t=np.asarray(d.tri_verts,'i4')
    if len(t)>3.2*len(tf) or not len(t):return None,'complex'
    x,y,z=u[t].transpose(1,0,2)
    if np.min(np.linalg.norm(np.cross(y-x,z-x),axis=1))<1.e-7:return None,'tiny'
    others=(part[f]>0).all(1);support=~select;remap=np.cumsum(support)-1
    assert len(f[others])+len(tf)==len(f)
    q={k:b for k,b in m.items()if k not in ('v0','nv','f0','nf')}
    q.update(boundary_clip=True,proxy_volume=final.volume())
    return (q,np.vstack([u,v[support]]),np.vstack([t,remap[f[others]]+len(u)]),np.r_[np.zeros(len(u),'u1'),part[support]]),'accepted'
def run(src,dest):
    s=Scene();s.work=before
    old={x[0]['id']:x for x in decode(s,'trees')}
    s.work=V/'review'/src;out=[];review=[]
    for new in decode(s,'trees'):
        key=new[0]['id'];result,why=exact(old[key],new)
        if result is None:
            a,*rest=new;result=({k:b for k,b in a.items()if k not in ('v0','nv','f0','nf')},*rest)
        review.append((key,why));out.append(result)
    s.work=V/'review'/dest;s.work.mkdir(exist_ok=True)
    print(Counter(b for a,b in review))
    dump(s.work/'boundary.json',review);groupfile(s,'trees',out)
if __name__=='__main__':run(*sys.argv[1:])

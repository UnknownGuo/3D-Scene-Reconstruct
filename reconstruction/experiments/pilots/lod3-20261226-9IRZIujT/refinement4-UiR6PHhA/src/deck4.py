"""Reversible fit of one lower equipment terrace under an over-high flat roof.
No changes to the source mesh. The replacement has an identical outer border.
"""
from bases4 import *
from rays4 import Roof,unit,left,length
from scipy.spatial import cKDTree
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient
from collections import Counter
def triangles(poly,z):
    # A true constrained triangulation, including holes and concave corners.
    out=[]
    for face in sh.get_parts(sh.constrained_delaunay_triangles(poly)):
        if face.area<1.e-10:continue
        a=np.array(orient(face,sign=1.).exterior.coords)[:3]
        out.append(np.c_[a,np.full(3,z)])
    need(abs(sum(.5*float(np.cross(f[1]-f[0],f[2]-f[0])[2]) for f in out)-poly.area)<1e-5,'cap area')
    return out
def shell(poly,high,low):
    faces=triangles(poly,low)
    for p in sh.get_parts(poly):
        if p.area<1.e-10:continue
        p=orient(p,sign=1.)
        for edge in [p.exterior,*p.interiors]:
            a=np.array(edge.coords)
            for x,y in zip(a,a[1:]):
                if length(y-x)<1e-7:continue
                # Interior wall normal points into the recess.
                u,v,w,t=np.r_[x,high],np.r_[y,high],np.r_[y,low],np.r_[x,low]
                faces.extend([np.array([u,v,w]),np.array([u,w,t])])
    return faces
def plane_parts(host,z):
    v,f,m=host['v'],host['f'],host['mat']
    T=v[f];normal=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0])
    flat=(np.max(np.abs(T[:,:,2]-z),axis=1)<.002)&(normal[:,2]>1.e-8)&(m==7)
    need(flat.any(),'unsupported roof plane')
    a=sh.union_all(sh.polygons(T[flat,:,:2]))
    need(abs(a.area-np.sum(.5*normal[flat,2]))<.0008,'self overlapping top')
    above=(T[:,:,2].max(1)>z+.002)&(abs(normal[:,2])>1.e-8)
    higher=sh.union_all(sh.polygons(T[above,:,:2])) if above.any() else sh.Polygon()
    return a,flat,higher
def level(r,centres,bar_z):
    # Estimate deck behind and around the cylinders from an independent mode of the primary MVS backprojections.
    ys,xs=np.where(np.isfinite(r.d['depth'])&r.mask&(r.d['counts']>=2))
    cloud=np.c_[xs,ys]*r.s
    mask=(cKDTree(centres).query(cloud)[0]<2.60)&(np.abs(r.Z[ys,xs]-r.zz)<.14)
    vals=bar_z-r.d['depth'][ys[mask],xs[mask]]
    bins=np.arange(1.12,2.36,.025)
    k=np.array([(np.abs(vals-v)<.085).sum()for v in bins])
    if not len(vals):return None
    chosen=bins[np.argmax(k)]
    pts=vals[abs(vals-chosen)<.11]
    if len(pts)*r.s**2<.21 or len(pts)<max(.017*len(vals),20):return None
    med=float(np.median(pts))
    return dict(z=bar_z-med,barrel_clearance=med,n=int(len(pts)),local_n=len(vals),support_m2=float(len(pts)*r.s**2),
                spread=float(np.median(np.abs(pts-med))),source='primary_depth_mode')
def propose(r,host,units,angle_u,angle_v,span,height,peer=None):
    """A correction needs independent support for a row AND a distinctly lower deck."""
    if len(units)<3:return None
    centres=np.array([u['xy']for u in units])
    if np.mean(abs(r.roof(centres)-r.zz)<.12)<.82:return None
    fit=level(r,centres,height)
    if fit is None:
        from ground4 import sparse_level
        fit=sparse_level(r,centres,height,peer=peer)
    if fit is None or not .24<r.zz-fit['z']<5.1:return None
    plane,_,higher=plane_parts(host,r.zz)
    safe=plane.difference(higher).buffer(-.085,join_style=2)
    U,V=angle_u,angle_v
    # Bounded to the local installation strip. Leave the outer edge and upper roof mass intact.
    boxes=[]
    for xy in centres:
        pts=np.array([xy+U*dx+V*dy for dx,dy in [(-span*.74,-1.09),(span*.74,-1.09),(span*.74,2.02),(-span*.74,2.02)]])
        boxes.append(Polygon(r.world(pts)))
    area=sh.union_all(boxes).buffer(.28,join_style=2).buffer(-.28,join_style=2)
    area=area.intersection(safe)
    pieces=[p for p in sh.get_parts(area)if p.area>.48]
    if not pieces:return None
    p=sh.set_precision(sh.union_all(pieces),.001).simplify(.01,preserve_topology=True)
    if not p.is_valid or not p.within(plane) or not p.disjoint(higher):return None
    if p.area<2.5 or p.area>plane.area*.79:return None
    return dict(top=float(np.median(host['v'][host['f'][plane_parts(host,r.zz)[1]],2])),floor=fit,
                cut=sh.to_geojson(p),area=float(p.area),original_area=float(plane.area),
                inferred=True,method='repeated bodies and MVS terrace',source_frames=sorted({i for u in units for i in u['frames']}))
def change(host,proposal):
    if not proposal:return host
    z=proposal['top'];b=proposal['floor']['z'];p=sh.from_geojson(proposal['cut'])
    upper,mask,higher=plane_parts(host,z)
    need(p.within(upper) and p.disjoint(higher),'cut outside eligible roof')
    T=triangles(upper-p,z)+shell(p,z,b)
    need(len(T)>0,'empty patch')
    F=np.array(T)
    # Deduplicate generated vertices. Never change the original walls or upper steps.
    V,idx=np.unique(F.reshape(-1,3),axis=0,return_inverse=True)
    faces=idx.reshape(-1,3)
    counts=Counter(tuple(sorted((int(a),int(b)))) for face in faces for a,b in zip(face,np.roll(face,1)))
    need(max(counts.values())==2 and all(v in (1,2)for v in counts.values()),'non-manifold terrace edge')
    boundary=sum(np.linalg.norm(V[i]-V[j]) for (i,j),c in counts.items() if c==1)
    need(abs(boundary-upper.length)<.001,'new open edge')
    need(all(min(V[i,2],V[j,2])>=z-1.e-6 for (i,j),c in counts.items()if c==1),'open lower seam')
    v,f,m=host['v'],host['f'],host['mat']
    return dict(v=np.vstack((v,V)),f=np.vstack((f[~mask],faces+len(v))),mat=np.r_[m[~mask],np.full(len(faces),7)],wall_count=host['wall_count'])
def ground_func(r,proposal):
    if proposal:
        p=sh.from_geojson(proposal['cut']);sh.prepare(p)
    else:p=None
    def check(v):
        if p is not None and sh.contains_xy(p,float(v[0]),float(v[1])):return proposal['floor']['z']
        t=r.local(v)
        need(r.distance(t)<.068,'off roof')
        return float(r.roof(t))
    return check
if __name__=='__main__':
    for k in sys.argv[1:]:
        r=Roof(DATA/k);s=load(r.q/'rows.json')
        if not s['machines']:continue
        h=base(k);m=s['model']
        d=propose(r,h,s['machines'],np.asarray(m['u']),np.asarray(m['v']),m['spacing'],m['z'])
        if not d:print(k,'no patch');continue
        upgraded=change(h,d)
        print(k,d['floor'],d['area'],len(upgraded['f']))

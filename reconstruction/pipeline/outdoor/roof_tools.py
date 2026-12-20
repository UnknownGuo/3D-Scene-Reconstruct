"""Typed geometry tools for one building. World units are metres, relative to the scene translation."""
from coreio import *
import shapely as sh
from shapely.ops import split as split_poly
import trimesh
from scipy.spatial import cKDTree,Delaunay
from scipy import ndimage as ndi
from view import norm,normals,raster,flat,paint,look
from dataclasses import dataclass
@dataclass
class Body:
    vertices: np.ndarray
    faces: np.ndarray
    name: str
    details: dict
    color_uv: object=None
    atlas: object=None
    @property
    def tri(self):return self.vertices[self.faces]
    def mesh(self):return trimesh.Trimesh(self.vertices,self.faces,process=False)
    def checks(self):
        body=self.mesh()
        require(np.isfinite(self.vertices).all() and body.is_winding_consistent and body.is_watertight and body.volume>1 and body.area_faces.min()>1e-7,'invalid closed volume')
        require(np.ptp(self.vertices,0).min()>.30 and np.ptp(self.vertices,0).max()<900,'degenerate extent')
        return dict(vertices=len(body.vertices),faces=len(body.faces),area=body.area,volume=body.volume,extent=np.ptp(self.vertices,0),min_face=body.area_faces.min(),closed=True)
    def export(self,out):
        out.mkdir(exist_ok=True,parents=True)
        trace=self.checks();kw=dict(v=self.vertices,f=self.faces)
        if self.color_uv is not None:
            from view import writepic
            kw.update(uv=self.color_uv);writepic(out/'atlas.png',self.atlas)
        np.savez_compressed(out/'mesh.npz',**kw)
        save(out/'body.json',dict(name=self.name,details=self.details,checks=trace,mesh=sha(out/'mesh.npz'),texture=sha(out/'atlas.png') if self.atlas is not None else None))
    @staticmethod
    def read(out):
        from PIL import Image
        meta=load(out/'body.json');require(meta['mesh']==sha(out/'mesh.npz'),'changed mesh')
        x=np.load(out/'mesh.npz')
        tex=None
        if meta['texture']:
            require(meta['texture']==sha(out/'atlas.png'),'changed atlas')
            tex=np.asarray(Image.open(out/'atlas.png').convert('RGB'))
        return Body(x['v'],x['f'],meta['name'],meta['details'],x.get('uv'),tex)
def orient(poly):
    r=poly.minimum_rotated_rectangle
    rr=np.asarray(r.exterior.coords);edges=np.diff(rr,axis=0)
    u=norm(edges[np.argmax(np.linalg.norm(edges,axis=1))])
    if u[0]<0:u=-u
    R=np.stack([u,[-u[1],u[0]]],1);c=np.array(r.centroid.coords[0]);half=np.max(abs((rr-c)@R),0)
    return c,R,half
def box(c,R,half):
    return sh.Polygon((np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*half)@R.T+c)
def data_subset(q,rec):
    p=sh.from_geojson(rec['polygon']);bc=np.array(rec['center'])
    raw=np.load(q.work/'points.npy',mmap_mode='r')
    x0,y0,x1,y1=p.buffer(2.5).bounds
    o=q.o
    parts=[]
    for j in range(0,len(raw),1000000):
        a=raw[j:j+1000000]
        good=(a[:,2]>rec['bottom']-2)&(a[:,2]<rec['top']+5)&(a[:,0]>x0+o[0])&(a[:,0]<x1+o[0])&(a[:,1]>y0+o[1])&(a[:,1]<y1+o[1])
        parts.append(a[good].astype('d')-np.r_[o,0.])
    points=np.concatenate(parts)
    return points[sh.contains_xy(p.buffer(2.3),*points[:,:2].T)]
def envelope(points,step):
    """One high but not maximum return per horizontal cell. Discard bare two-point spikes."""
    xy=np.floor(points[:,:2]/step).astype(int);xy-=xy.min(0)
    cell=xy[:,0]*(xy[:,1].max()+1)+xy[:,1]
    idx=np.lexsort((points[:,2],cell));u,start,n=np.unique(cell[idx],return_index=True,return_counts=True)
    return points[idx[start+np.round(.7*(n-1)).astype(int)]]
def robust(A,y,s=.18):
    require(len(y)>=max(12,A.shape[1]*3),'not enough geometric evidence')
    b=np.linalg.lstsq(A,y,rcond=None)[0]
    for _ in range(10):
        res=abs(A@b-y);sigma=max(s,np.median(res)*1.6)
        w=(1/np.sqrt(1+(res/sigma)**2))[:,None]
        b=np.linalg.lstsq(A*w,y*w[:,0],rcond=None)[0]
    return b
def height_field(pts,poly,bottom,top):
    step=np.clip(np.sqrt(poly.area)/85,.10,.48)
    high=bottom+.45*(top-bottom)
    clipped=pts[(pts[:,2]>max(high,top-min(6.,max(1.7,(top-bottom)*.42))))&(pts[:,2]<top+max(2.8,min(5.,np.sqrt(poly.area)*.12)))]
    require(len(clipped)>60,'sparse roof')
    eligible=clipped[sh.contains_xy(poly.buffer(1.0),*clipped[:,:2].T)]
    data=envelope(eligible,step)
    require(len(data)>40,'no coherent high sample')
    # Remove isolated roof strata and discontinuities typical of triangulated walls.
    D,I=cKDTree(data[:,:2]).query(data[:,:2],k=9)
    keep=(abs(data[I,2]-data[:,2,None])<(.23+.63*D))&(D<max(step*5,.9))
    good=data[keep.sum(1)>=6]
    require(len(good)>=36,'no reliable plane')
    return good,step
def footprint(pts,p):
    c,R,w=orient(p);occ=p.area/np.prod(2*w)
    result=dict(original_area=p.area,occupancy=occ,changed=False)
    if len(p.interiors) or occ<.74:return p,c,R,w,result
    step=np.clip(.016*min(w),.04,.25)
    opts=[]
    for a in np.radians(np.linspace(-12,12,97)):
        B=R@np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
        v=(pts[:,:2]-c)@B
        lo,hi=np.percentile(v,[.65,99.35],axis=0)
        center=c+((lo+hi)*.5)@B.T;half=(hi-lo)*.5+step
        if min(half)<1:continue
        r=box(center,B,half)
        covered=sh.contains_xy(r.buffer(step),*pts[:,:2].T).mean()
        score=r.area/(covered**8)*(1+.003*(a/.11)**2)
        opts.append((score,r,center,B,half))
    if not opts:return p,c,R,w,result
    _,r,c1,B,h=min(opts,key=lambda x:x[0])
    overlap=p.intersection(r).area/p.union(r).area
    if overlap<.54 or not .62<r.area/p.area<1.55:return p,c,R,w,result
    if h[1]>h[0]:
        h=h[::-1];B=B[:,::-1].copy();B[:,1]*=-1
    return r,c1,B,h,dict(result,changed=True,overlap=overlap,new_area=r.area)
def split_lines(poly,lines):
    parts=[poly]
    for line in lines:
        seq=[]
        for t in parts:
            for piece in split_poly(t,line).geoms:
                if piece.area>1.e-8:seq.append(piece)
        parts=seq
    return parts
def triangles(parts):
    ps=[]
    for part in parts:
        if part.area<1e-8:continue
        if part.geom_type not in ('MultiPolygon','Polygon'):continue
        ti=sh.constrained_delaunay_triangles(part)
        raw=sh.get_coordinates(ti)
        if len(raw):ps.append(raw.reshape(-1,4,2)[:,:3])
    require(ps,'no faces')
    v,ids=np.unique(np.round(np.vstack(ps).reshape(-1,2),6),axis=0,return_inverse=True)
    faces=ids.reshape(-1,3)
    tri=v[faces];u=tri[:,1]-tri[:,0];w=tri[:,2]-tri[:,0]
    ar=u[:,0]*w[:,1]-u[:,1]*w[:,0]
    faces[ar<0]=faces[ar<0,::-1]
    return v,faces[np.abs(ar)>2e-7]
def solid(parts,base,fun):
    xy,f=triangles(parts)
    m=trimesh.creation.extrude_triangulation(xy,f,1.,process=False)
    m.merge_vertices(digits_vertex=6)
    high=m.vertices[:,2]>.5
    m.vertices[~high,2]=float(base);z=fun(m.vertices[high,:2])
    require(np.isfinite(z).all() and min(z)-base>1.3,'roof intersects grade')
    m.vertices[high,2]=z
    if m.volume<0:m.invert()
    return m
def toolset(xyz,rec):
    p=sh.from_geojson(rec['polygon']);base,top=rec['bottom'],rec['top']
    good,step=height_field(xyz,p,base,top)
    poly,c,R,h,rect=footprint(good,p)
    good=good[sh.contains_xy(poly.buffer(-.07),*good[:,:2].T)]
    require(len(good)>35,'no interior depth')
    uv=(good[:,:2]-c)@R;z=good[:,2]
    seal=dict(xy=c,basis=R,half=h,evidence=len(z),sampling=step,footprint=rect,ring=sh.to_geojson(poly),base=base)
    out={};errors={}
    def add(name,parts,fun,desc):
        try:
            body=solid(parts,base,fun)
            err=abs(z-fun(good[:,:2]))
            score=stats(err)
            meta=dict(seal,fit=score,**desc)
            candidate=Body(body.vertices.copy(),body.faces.copy(),name,meta)
            candidate.checks();out[name]=candidate
        except Exception as exc:errors[name]=str(exc)[:160]
    def line(a,b):
        return sh.LineString(np.asarray([a,b])@R.T+c)
    # Sloped plane (including flat), cross-ridge and hip/pyramidal roof hypotheses.
    A=np.column_stack([np.ones(len(z)),uv])
    b=robust(A,z)
    if np.linalg.norm(b[1:])<.22:
        add('plane',[poly],lambda x:((x-c)@R)@b[1:]+b[0],dict(elevation=b[0],slope=b[1:]))
    for name in ('gable','hip'):
        if len(poly.interiors) or rect['occupancy']<.68:continue
        L,W=h;opts=[]
        for ratio in ([None] if name=='gable' else sorted(set([min(L/W,k) for k in [.50,.75,1.,1.25,1.6,2.0]]+[L/W]))):
            offsets=[0] if name=='hip' else [0,-.15,.15,-.30,.30]
            for shift in offsets:
                def roof(q,ratio=ratio,shift=shift,W=W,L=L):
                    x,y=q.T
                    ramp=1-abs(y-W*shift)/np.where(y>=W*shift,W*(1-shift),W*(1+shift))
                    return ramp if ratio is None else np.minimum(ramp,(L-abs(x))/(W*ratio))
                val=roof(uv);a=robust(np.stack([np.ones(len(z)),val],1),z)
                r=abs(a[0]+a[1]*val-z);score=np.median(r)+.35*np.percentile(r,80)
                if a[1]>.19 and a[1]<min(16,1.8*W) and (ratio is None or a[1]<1.8*W*ratio):
                    opts.append((score,ratio,shift,a,roof))
        if not opts:continue
        _,k,offset,a,func=min(opts,key=lambda x:x[0])
        lines=[line([-L*2,offset*W],[L*2,offset*W])]
        if k is not None:
            for sx in [-1,1]:
                for sy in [-1,1]:
                    frompt=np.array([sx*(L-k*W),0])
                    v=np.array([sx*k*W,sy*W])
                    lines.append(line(frompt-3*max(L/W,1)*v,frompt+3*max(L/W,1)*v))
        add(name,split_lines(poly,lines),lambda x:a[0]+a[1]*func((x-c)@R),dict(eaves=a[0],rise=a[1],ridge_offset=offset*W,run=k*W if k else None,profile=name))
    # A bounded piecewise-planar alternative for compound roofs; never extrapolate beyond source outline.
    try:
        spacing=np.clip(np.sqrt(poly.area)/19.,.65,3.5)
        axes=[np.linspace(-u,u,max(4,round(2*u/spacing)+1)) for u in h]
        nodes=np.stack(np.meshgrid(*axes),-1).reshape(-1,2)@R.T+c
        nodes=nodes[sh.contains_xy(poly.buffer(-.28*spacing),*nodes.T)]
        ring=sh.get_coordinates(sh.segmentize(poly,spacing))
        nodes=np.unique(np.round(np.vstack([nodes,ring]),6),axis=0)
        cells=Delaunay(nodes).simplices
        parts=sh.get_parts(sh.intersection(sh.polygons(nodes[cells]),poly))
        parts=[t for t in parts if t.area>1.e-5 and t.geom_type=='Polygon']
        tree=cKDTree(good[:,:2])
        def smooth(x):
            d,i=tree.query(x,k=min(18,len(good)))
            v=good[i,2];y=np.median(v,1)
            w=np.exp(-((v-y[:,None])/.5)**2)/(d+.12)
            return np.clip((w*v).sum(1)/w.sum(1),np.percentile(z,1)-.05,np.percentile(z,99)+.05)
        if len(parts)<4200:
            add('facets',parts,smooth,dict(spacing=spacing,profile='piecewise planar envelope'))
    except Exception as exc:errors['facets']=str(exc)[:160]
    return out,errors
